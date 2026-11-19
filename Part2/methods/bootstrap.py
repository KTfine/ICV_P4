"""Training-RGB-only, paired buffered bootstrap selection for the i3dgs adapter.

Both policies inspect the same prefix and match graph. This is a project
ablation, not an upstream option or a reproduction of another method.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import time

from dataset import object_hash


STRATEGIES = ("native", "buffered_reliable", "buffered_diverse")


class NativeKeyframeAudit:
    """Observe native decisions without new matching, RNG draws or selection rules.

    Only the main task's detector/matcher are observed. The pose initializer's
    matcher is not replaced, and returned tensors and native decisions are not
    modified. GPU scalar reads may add synchronization overhead to timings.
    """

    class _Callable:
        def __init__(self, original, call):
            self.original, self.call = original, call

        def __call__(self, *args, **kwargs):
            return self.call(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self.original, name)

    def __init__(self, task, image_ids):
        self.task, self.image_ids = task, list(image_ids)
        self.originals, self.module_originals, self.descriptor_ids = {}, {}, {}
        self.data = {"version": "native-keyframe-observer-v1", "selection_modified": False,
                     "features": [], "task_matches": [], "bootstrap_frames": [],
                     "bootstrap_attempts": [], "incremental_attempts": []}

    def install(self):
        task = self.task
        for name in ("initialize_modules", "_process_bootstrap_frame", "incremental_recons"):
            self.originals[name] = getattr(task, name)

        def initialize_modules():
            result = self.originals["initialize_modules"]()
            self.module_originals = {name: getattr(task, name) for name in ("detector", "matcher")}
            native_bootstrap = task.pose_initializer.initialize_bootstrap
            self.module_originals["initialize_bootstrap"] = native_bootstrap

            def detect(*args, **kwargs):
                described = self.module_originals["detector"](*args, **kwargs)
                rank = len(self.data["features"])
                # Optional later observation replay is not a new native input.
                if rank < len(self.image_ids):
                    image_id = self.image_ids[rank]
                    self.descriptor_ids[id(described)] = image_id
                    valid = int(described.feats.abs().sum(dim=-1).ne(0).sum().item())
                    self.data["features"].append({"image_id": image_id,
                        "allocated": described.num_kpts, "valid": valid,
                        "cap_reached": valid == described.num_kpts})
                return described

            def match(first, second, *args, **kwargs):
                import torch
                result = self.module_originals["matcher"](first, second, *args, **kwargs)
                count = len(result.kpts) if result is not None else 0
                median = (float(torch.linalg.vector_norm(result.kpts - result.kpts_other, dim=-1).median())
                          if count else None)
                self.data["task_matches"].append({
                    "stage": getattr(task, "_part2_geometry_stage", "native"),
                    "first": self.descriptor_ids.get(id(first)), "second": self.descriptor_ids.get(id(second)),
                    "phase": "bootstrap" if task._recon_bootstrap_keyframe_dicts is not None else "incremental",
                    "count": count, "median_displacement_px": median,
                    "passes_bootstrap_match_count": count >= task.args.min_bootstrap_matches_count,
                    "passes_incremental_match_count": count >= task.args.min_init_matches_count,
                    "passes_displacement": median is not None and median > task.min_displacement})
                return result

            def initialize_bootstrap(descriptors, keyframes, ordered):
                record = {"image_ids": [Path(item["info"]["name"]).stem for item in keyframes],
                          "ordered": bool(ordered), "success": False}
                self.data["bootstrap_attempts"].append(record)
                result = native_bootstrap(descriptors, keyframes, ordered)
                record["success"] = result[0] is not None
                return result

            task.detector = self._Callable(self.module_originals["detector"], detect)
            task.matcher = self._Callable(self.module_originals["matcher"], match)
            task.pose_initializer.initialize_bootstrap = initialize_bootstrap
            return result

        def bootstrap_frame(image, info, descriptors, vpr, frame_id, pbar):
            before = task._recon_bootstrap_keyframe_dicts
            entry = {"image_id": Path(info["name"]).stem, "input_rank": int(frame_id),
                     "candidate_count_before": len(before), "ordered_before": bool(task._recon_ordered_bootstrap)}
            result = self.originals["_process_bootstrap_frame"](image, info, descriptors, vpr, frame_id, pbar)
            after = task._recon_bootstrap_keyframe_dicts
            entry.update(candidate_count_after=len(after) if after is not None else None,
                         initialized=after is None, ordered_after=bool(task._recon_ordered_bootstrap))
            self.data["bootstrap_frames"].append(entry)
            return result

        def incremental(*args, **kwargs):
            info = args[1] if len(args) > 1 else kwargs["info"]
            result = self.originals["incremental_recons"](*args, **kwargs)
            self.data["incremental_attempts"].append({"image_id": Path(info["name"]).stem,
                 "stage": getattr(task, "_part2_geometry_stage", "native"),
                 "accepted": bool(result[0]), "reason": "accepted" if result[0] else str(result[1])})
            return result

        task.initialize_modules = initialize_modules
        task._process_bootstrap_frame = bootstrap_frame
        task.incremental_recons = incremental

    def restore(self):
        for name, value in self.originals.items():
            setattr(self.task, name, value)
        for name in ("detector", "matcher"):
            if name in self.module_originals:
                setattr(self.task, name, self.module_originals[name])
        if "initialize_bootstrap" in self.module_originals:
            self.task.pose_initializer.initialize_bootstrap = self.module_originals["initialize_bootstrap"]


@dataclass(frozen=True)
class Edge:
    count: int
    displacement: float
    coverage: float

    def reliability(self, num_kpts):
        return self.count / num_kpts * math.sqrt(self.coverage)


def edge_at(edges, first, second):
    return edges[tuple(sorted((first, second)))]


def grow_subset(edges, size, anchor, target, *, min_matches, displacement_floor,
                num_kpts, diversity_weight):
    """Grow a connected set; displacement is a 2D proxy, not camera parallax."""
    selected = list(anchor)
    while len(selected) < target:
        candidates = []
        for candidate in range(size):
            if candidate in selected:
                continue
            supported = [edge_at(edges, candidate, member) for member in selected
                         if edge_at(edges, candidate, member).count >= min_matches]
            if not supported or any(edge.displacement <= displacement_floor for edge in supported):
                continue
            reliability = max(edge.reliability(num_kpts) for edge in supported)
            spread = min(1.0, min(edge.displacement for edge in supported) / (4 * displacement_floor))
            candidates.append((reliability + diversity_weight * spread, -candidate, candidate))
        if not candidates:
            break
        selected.append(max(candidates)[2])
    return selected


def paired_selection(edges, size, target, *, min_matches, min_seed_matches,
                     displacement_floor, num_kpts, diversity_weight, force=False):
    """Use a common anchor and a joint feasibility gate before choosing a pool.

Up to 32 strongest valid anchors are tried in a deterministic order. At the
end of the input stream, both policies use the same reduced camera budget.
"""
    anchors = sorted(
        (pair for pair, edge in edges.items()
         if edge.count >= min_seed_matches and edge.displacement > displacement_floor),
        key=lambda pair: (-edges[pair].reliability(num_kpts), pair),
    )[:32]
    best = None
    best_key = None
    for anchor in anchors:
        kwargs = dict(min_matches=min_matches, displacement_floor=displacement_floor,
                      num_kpts=num_kpts)
        reliable = grow_subset(edges, size, anchor, target, diversity_weight=0.0, **kwargs)
        diverse = grow_subset(edges, size, anchor, target, diversity_weight=diversity_weight, **kwargs)
        shared_count = min(len(reliable), len(diverse))
        key = (shared_count, len(reliable) + len(diverse), edges[anchor].reliability(num_kpts))
        if best is None or key > best_key:
            best_key = key
            best = {"anchor": list(anchor), "buffered_reliable": reliable[:shared_count],
                    "buffered_diverse": diverse[:shared_count], "camera_count": shared_count}
        if shared_count == target:
            return best
    return best if force else None


class BufferedBootstrap:
    """Buffer approved inputs, then delegate map construction to the native code."""

    def __init__(self, task, parameters, image_ids, seed):
        self.task = task
        self.parameters = parameters
        self.image_ids = list(image_ids)
        self.seed = seed
        self.buffer = []
        self.edges = {}
        self.next_size = min(parameters["pool_size"], len(image_ids))
        self.original_process = task._process_bootstrap_frame
        self.seconds = 0.0
        self.diagnostics = {"strategy": parameters["strategy"], "attempts": [],
                            "input_ids_sha256": object_hash(self.image_ids)}

    def _pair_seed(self, first, second):
        names = [self.image_ids[index] for index in sorted((first, second))]
        payload = f"{self.seed}:{names[0]}:{names[1]}".encode("utf-8")
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**31)

    def _match(self, first, second, **kwargs):
        import torch
        # Selection must not consume the reconstruction's stochastic BA stream.
        # The same pair-specific stream is replayed during native bootstrap BA.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(self._pair_seed(first, second))
            return self.task.matcher(self.buffer[first]["kpts"], self.buffer[second]["kpts"],
                                     rotation_idx=0, **kwargs)

    def _coverage(self, points):
        import torch
        if not len(points):
            return 0.0
        scale = points.new_tensor([self.task.width, self.task.height])
        bins = ((points / scale) * 8).floor().long().clamp(0, 7)
        return torch.unique(bins[:, 0] + 8 * bins[:, 1]).numel() / 64

    def _extend_graph(self):
        import torch
        for first in range(len(self.buffer)):
            for second in range(first + 1, len(self.buffer)):
                if (first, second) in self.edges:
                    continue
                matches = self._match(first, second, remove_outliers=True,
                                      use_lightglue=self.task.args.use_lightglue)
                count = len(matches.kpts)
                displacement = (torch.linalg.vector_norm(matches.kpts - matches.kpts_other, dim=-1)
                                .median().item()) if count else 0.0
                coverage = min(self._coverage(matches.kpts), self._coverage(matches.kpts_other))
                self.edges[first, second] = Edge(count, float(displacement), coverage)

    def process(self, image, info, desc_kpts, vpr_feature, frame_id, pbar):
        import torch
        image_id = Path(info["name"]).stem
        if frame_id != len(self.buffer) or image_id != self.image_ids[frame_id]:
            raise RuntimeError("Buffered bootstrap requires the exact frozen input order.")
        self.buffer.append({"image": image.cpu(), "info": info,
                            "vpr_feature": vpr_feature, "kpts": desc_kpts})
        is_last = frame_id == len(self.image_ids) - 1
        if len(self.buffer) < self.next_size:
            self._update_progress(pbar, frame_id)
            return True

        started = time.perf_counter()
        self._extend_graph()
        target = self.task.args.num_keyframes_miniba_bootstrap
        plan = paired_selection(
            self.edges, len(self.buffer), target,
            min_matches=max(self.task.args.min_init_matches_count, self.task.args.min_match_count),
            min_seed_matches=max(self.task.args.min_bootstrap_matches_count, self.task.args.min_match_count),
            displacement_floor=self.task.min_displacement, num_kpts=self.task.args.num_kpts,
            diversity_weight=self.parameters["diversity_weight"], force=is_last,
        )
        torch.cuda.synchronize()
        self.seconds += time.perf_counter() - started
        self.diagnostics["attempts"].append({"pool_size": len(self.buffer), "shared_feasible": plan is not None})
        if plan is None:
            if is_last:
                raise RuntimeError("Neither paired selector found a shared valid bootstrap anchor.")
            self.next_size = min(len(self.image_ids), self.next_size + self.parameters["pool_step"])
            self._update_progress(pbar, frame_id)
            return True

        selected_indices = sorted(plan[self.parameters["strategy"]])
        pool_ids = self.image_ids[:len(self.buffer)]
        self.diagnostics.update(
            candidate_pool_ids=pool_ids, candidate_pool_sha256=object_hash(pool_ids),
            pair_graph_sha256=object_hash([
                [*pair, edge.count, round(edge.displacement, 4), edge.coverage]
                for pair, edge in sorted(self.edges.items())
            ]),
            anchor_ids=[pool_ids[index] for index in plan["anchor"]],
            paired_selected_ids={policy: [pool_ids[index] for index in sorted(plan[policy])]
                                 for policy in STRATEGIES[1:]},
            selected_ids=[pool_ids[index] for index in selected_indices],
            selected_count=len(selected_indices), target_count=target,
            reduced_budget_fallback=len(selected_indices) < target,
            matched_pairs=len(self.edges), selection_seconds=self.seconds,
        )
        print(f"Buffered bootstrap: strategy={self.parameters['strategy']}; "
              f"pool={len(pool_ids)}; selected={self.diagnostics['selected_ids']}; "
              f"selection_seconds={self.seconds:.3f}", flush=True)

        # The native frame processor appends the current frame and handles all
        # map construction and shelving. No candidate is removed from inputs.
        self.task._recon_bootstrap_keyframe_dicts = self.buffer[:-1].copy()
        self.task._recon_ordered_bootstrap = False
        original_select = self.task.try_bootstrap_from_shelf
        original_matcher = self.task.pose_initializer.matcher
        descriptor_indices = {id(entry["kpts"]): index for index, entry in enumerate(self.buffer)}

        def select_from_shelf(shelf, force=False):
            if [Path(entry["info"]["name"]).stem for entry in shelf] != pool_ids:
                raise RuntimeError("Native bootstrap received a different candidate pool.")
            selected = [shelf[index] for index in selected_indices]
            return selected, [entry["kpts"] for entry in selected]

        def replay_match(first, second, rotation_idx, **kwargs):
            first_index, second_index = descriptor_indices[id(first)], descriptor_indices[id(second)]
            if rotation_idx != 0 or first_index >= second_index:
                raise RuntimeError("Bootstrap matching order differs from the frozen pair graph.")
            matches = self._match(first_index, second_index, **kwargs)
            expected = self.edges[first_index, second_index].count
            if expected >= kwargs.get("min_match_count", 0) and (matches is None or len(matches.kpts) != expected):
                raise RuntimeError("Bootstrap matching did not reproduce its selection graph.")
            return matches

        self.task.try_bootstrap_from_shelf = select_from_shelf
        self.task.pose_initializer.matcher = replay_match
        try:
            result = self.original_process(image, info, desc_kpts, vpr_feature, frame_id, pbar)
        finally:
            self.task.try_bootstrap_from_shelf = original_select
            self.task.pose_initializer.matcher = original_matcher
        if self.task._recon_bootstrap_keyframe_dicts is not None:
            # Do not let one policy silently enlarge a pool already shared with
            # the other. Unexpected BA failure is an experiment failure.
            raise RuntimeError("Native initialization failed on the jointly frozen candidate pool.")
        self.buffer.clear()
        self.edges.clear()
        return result

    def _update_progress(self, pbar, frame_id):
        task = self.task
        task.update_pbar(pbar, task._recon_metrics, task._recon_runtimes,
                         task._recon_shelf_dicts, task._recon_kf_stats, frame_id)
