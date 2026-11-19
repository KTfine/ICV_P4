"""Controlled, training-only temporal-window greedy and chain-DP bootstrap.

The objective is a reconstruction-quality proxy, not a differentiable rendering
loss. Exactness applies only to this frozen layered graph and additive score.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

from methods.bootstrap import BufferedBootstrap, Edge
from dataset import file_hash, object_hash

VERSION = "native-prefix-window-chain-v2"
STRATEGIES = ("window_greedy", "window_dp")
SCORE_VERSION = "window-reliability-anchor-v1"


def resolve_scoring(parameters):
    """Validate an opt-in objective without changing legacy effective settings."""
    expected = {"mode", "quality_weight", "anchor_weight", "inlier_saturation"}
    if set(parameters) != expected or parameters["mode"] not in ("legacy", "reliability"):
        raise ValueError("Unknown window scoring mode or fields.")
    for name in ("quality_weight", "anchor_weight", "inlier_saturation"):
        value = parameters[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Window {name} must be finite and nonnegative.")
    if parameters["inlier_saturation"] <= 0:
        raise ValueError("Window inlier_saturation must be positive.")
    if parameters["mode"] == "legacy":
        if any(parameters[k] != v for k, v in
               {"quality_weight": .1, "anchor_weight": 0., "inlier_saturation": 800}.items()):
            raise ValueError("Set window scoring mode to reliability before changing its weights.")
        return None
    return {**parameters, "version": SCORE_VERSION,
            "pair_score": "sqrt(min(robust_match_count/inlier_saturation,1)*matched_grid_coverage)",
            "node_score": "quality_weight*legacy_image_quality-anchor_weight*normalized_anchor_rank_distance",
            "anchor_distance": "absolute_input_rank_offset/max(1,left_window_radius,right_window_radius)",
            "displacement": "unchanged_raw_feasibility_gate_only_no_score_bonus"}


def refined_scores(windows, quality, edges, anchors, parameters):
    """Build additive reliability/anchor scores using training metadata only.

    Robust matches and raw NN gate matches can come from different matchers;
    their count ratio is deliberately not treated as an inlier probability.
    These proxies are not triangulation-angle or calibrated pose guarantees.
    """
    if len(anchors) != len(windows) or any(a not in w for a, w in zip(anchors, windows)):
        raise ValueError("Each temporal window must contain its frozen native anchor.")
    node_scores = {}
    for anchor, window in zip(anchors, windows):
        radius = max(1, anchor - min(window), max(window) - anchor)
        for index in window:
            offset = abs(index - anchor) / radius
            node_scores[index] = (parameters["quality_weight"] * quality[index]
                                  - parameters["anchor_weight"] * offset)
    pair_scores = {pair: math.sqrt(min(1., edge.count / parameters["inlier_saturation"]) * edge.coverage)
                   for pair, edge in edges.items()}
    return node_scores, pair_scores


def temporal_windows(size, anchors):
    """Partition by midpoint in approved input rank, fixing the first anchor."""
    if (len(anchors) < 2 or anchors != sorted(set(anchors)) or anchors[0] != 0
            or anchors[-1] >= size):
        raise ValueError("Expected ordered native anchors beginning with input zero.")
    boundaries = [(a + b) // 2 for a, b in zip(anchors, anchors[1:])]
    windows = [[0]]
    for index in range(1, len(anchors)):
        end = boundaries[index] if index < len(boundaries) else size - 1
        windows.append(list(range(boundaries[index - 1] + 1, end + 1)))
    if any(anchor not in window for anchor, window in zip(anchors, windows)):
        raise ValueError("A native anchor is outside its temporal window.")
    return windows


def load_plan(path):
    """Freeze training-only identity and native boundary metadata in parameters."""
    path = Path(path).resolve()
    plan = json.loads(path.read_text())
    if set(plan) != {"version", "seed", "source_round", "cells"} or plan["version"] != VERSION:
        raise ValueError("Unexpected window-plan schema/version.")
    if plan["seed"] != 42 or len(plan["cells"]) != 6:
        raise ValueError("The paired window study requires seed 42 and six cells.")
    identities = set()
    for cell in plan["cells"]:
        if set(cell) != {"dataset", "setting", "input_ids", "prefix_count", "native_ids", "source_sha256"}:
            raise ValueError("Window plans must contain training selection metadata only.")
        ids, count = cell["input_ids"], cell["prefix_count"]
        if len(set(ids)) != len(ids) or not 2 <= count <= len(ids):
            raise ValueError("Invalid training membership or native bootstrap boundary.")
        anchors = [ids.index(name) for name in cell["native_ids"]]
        temporal_windows(count, anchors)
        identity = (cell["dataset"], cell["setting"])
        if identity in identities:
            raise ValueError("Duplicated dataset/setting in window plan.")
        identities.add(identity)
    if identities != {(d, s) for d in ("waymo-405841", "dl3dv-2", "re10k-1") for s in ("full", "sparse")}:
        raise ValueError("The window plan must cover all three datasets in both settings.")
    return {"path": str(path), "sha256": file_hash(path), "contents": plan}


def connection_score(edge, num_kpts, floor):
    """Equal-weight inlier count, spatial coverage and capped 2D displacement."""
    return (min(1.0, edge.count / num_kpts) + edge.coverage
            + min(1.0, max(0.0, edge.displacement / floor - 1.0))) / 3


def solve_paths(windows, quality, edges, *, min_matches, min_seed_matches,
                displacement_floor, num_kpts, gate_edges=None, min_robust_matches=0,
                node_scores=None, pair_scores=None):
    """Share graph, objective and feasibility; differ only in reward lookahead."""
    if len(windows[0]) != 1 or any(not window for window in windows):
        raise ValueError("A fixed first image and nonempty temporal windows are required.")
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in quality.values()):
        raise ValueError("Image quality must be finite and normalized to [0, 1].")
    nodes = quality if node_scores is None else node_scores
    indices = {i for window in windows for i in window}
    if not indices <= nodes.keys() or any(not math.isfinite(nodes[i]) for i in indices):
        raise ValueError("Every candidate needs a finite node score.")
    if pair_scores is not None and (set(pair_scores) != set(edges)
                                   or any(not math.isfinite(v) for v in pair_scores.values())):
        raise ValueError("Pair scores must be finite and cover the exact shared graph.")
    scores = {}
    for layer in range(1, len(windows)):
        threshold = min_seed_matches if layer == 1 else min_matches
        for first in windows[layer - 1]:
            for second in windows[layer]:
                edge = edges[first, second]
                gate = edge if gate_edges is None else gate_edges[first, second]
                if (gate.count >= threshold and gate.displacement > displacement_floor
                        and edge.count >= min_robust_matches):
                    scores[first, second] = (connection_score(edge, num_kpts, displacement_floor)
                                             if pair_scores is None else pair_scores[first, second])
    # Boolean reachability does not inspect future rewards. Both algorithms use
    # the same graph, and greedy cannot win/lose just by becoming stranded.
    reachable = [set() for _ in windows]
    reachable[-1].update(windows[-1])
    for layer in range(len(windows) - 2, -1, -1):
        reachable[layer] = {i for i in windows[layer]
                            if any((i, j) in scores for j in reachable[layer + 1])}
    first = windows[0][0]
    if first not in reachable[0]:
        raise ValueError("No complete path under the frozen shared gates; no budget/pool fallback is allowed.")

    def total(path):
        return math.fsum(nodes[i] for i in path) + math.fsum(scores[i, j] for i, j in zip(path, path[1:]))

    greedy = [first]
    for layer in range(1, len(windows)):
        choices = [j for j in windows[layer] if j in reachable[layer] and (greedy[-1], j) in scores]
        greedy.append(min(choices, key=lambda j: (-(nodes[j] + scores[greedy[-1], j]), j)))
    states = {first: (nodes[first], (first,))}
    for layer in range(1, len(windows)):
        following = {}
        for second in windows[layer]:
            choices = [(value + nodes[second] + scores[first, second], path + (second,))
                       for first, (value, path) in states.items() if (first, second) in scores]
            if choices:
                following[second] = min(choices, key=lambda item: (-item[0], item[1]))
        states = following
    dp = list(min(states.values(), key=lambda item: (-item[0], item[1]))[1])
    if total(dp) + 1e-10 < total(greedy):
        raise RuntimeError("DP underperformed a feasible greedy path on its own objective.")
    return {"window_greedy": {"indices": greedy, "score": total(greedy)},
            "window_dp": {"indices": dp, "score": total(dp)},
            "feasible_edges": len(scores), "reachable_counts": [len(s) for s in reachable]}


class WindowBootstrap(BufferedBootstrap):
    """Replace native bootstrap membership only; do not add a recovery shelf."""

    def __init__(self, task, parameters, image_ids, seed, workspace):
        super().__init__(task, parameters, image_ids, seed)
        plan = parameters["window_plan"]["contents"]
        if seed != plan["seed"]:
            raise ValueError("Window selection seed differs from its frozen plan.")
        cells = [cell for cell in plan["cells"] if cell["input_ids"] == self.image_ids]
        if len(cells) != 1:
            raise ValueError("No unique native boundary for these exact approved inputs.")
        self.cell, self.workspace = cells[0], Path(workspace)
        self.next_size = self.cell["prefix_count"]
        anchors = [self.image_ids.index(name) for name in self.cell["native_ids"]]
        self.windows = temporal_windows(self.next_size, anchors)
        self.gate_edges = {}
        self.diagnostics.update(version=VERSION, native_ids=self.cell["native_ids"],
                                prefix_count=self.next_size, target_count=len(anchors),
                                unused_prefix_policy="discard_as_native_redundant_inputs_no_extra_shelf",
                                ordered_initializer=True)

    def _quality(self):
        import cv2
        import numpy as np
        raw = []
        for entry in self.buffer:
            rgb = entry["image"][0].permute(1, 2, 0).float().numpy()
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
            desc = entry["kpts"]
            valid = desc.feats.abs().sum(dim=-1).ne(0)
            coverage = self._coverage(desc.kpts_flat()[valid])
            raw.append({"laplacian_variance": sharpness, "feature_coverage": coverage})
        values = np.log1p([row["laplacian_variance"] for row in raw])
        low, high = np.percentile(values, [10, 90])
        normalized = np.clip((values - low) / (high - low), 0, 1) if high > low else np.full(len(raw), .5)
        for row, sharpness in zip(raw, normalized):
            row.update(normalized_sharpness=float(sharpness), quality=float((sharpness + row["feature_coverage"]) / 2))
        return raw

    def _graph(self):
        import torch
        for previous, current in zip(self.windows, self.windows[1:]):
            for first in previous:
                for second in current:
                    # The native online gate uses upright raw NN matches, not
                    # robust-filtered matches. Keep its displacement semantics.
                    raw = self._match(first, second, remove_outliers=False, use_lightglue=False)
                    raw_count = len(raw.kpts)
                    raw_displacement = float(torch.linalg.vector_norm(raw.kpts - raw.kpts_other, dim=-1).median()) if raw_count else 0.0
                    self.gate_edges[first, second] = Edge(raw_count, raw_displacement, 0.0)
                    matches = self._match(first, second, remove_outliers=True,
                                          use_lightglue=self.task.args.use_lightglue)
                    count = len(matches.kpts)
                    displacement = float(torch.linalg.vector_norm(matches.kpts - matches.kpts_other, dim=-1).median()) if count else 0.0
                    coverage = min(self._coverage(matches.kpts), self._coverage(matches.kpts_other))
                    self.edges[first, second] = Edge(count, displacement, coverage)

    def process(self, image, info, desc_kpts, vpr_feature, frame_id, pbar):
        import torch
        if frame_id != len(self.buffer) or Path(info["name"]).stem != self.image_ids[frame_id]:
            raise RuntimeError("Window bootstrap requires the frozen training order.")
        if info["is_test"] or "Rt" in info or "focal" in info:
            raise RuntimeError("Only training RGB may enter window selection.")
        self.buffer.append({"image": image.cpu(), "info": info, "kpts": desc_kpts, "vpr_feature": vpr_feature})
        if len(self.buffer) < self.next_size:
            self._update_progress(pbar, frame_id)
            return True
        started = time.perf_counter()
        quality = self._quality()
        self._graph()
        graph_seconds = time.perf_counter() - started
        graph = {"windows": self.windows, "quality": quality,
                 "edges": [[i, j, e.count, e.displacement, e.coverage] for (i, j), e in sorted(self.edges.items())],
                 "gate_edges": [[i, j, e.count, e.displacement, e.coverage] for (i, j), e in sorted(self.gate_edges.items())]}
        (self.workspace / "bootstrap-graph.json").write_text(json.dumps(graph, indent=2, allow_nan=False) + "\n")
        solver_started = time.perf_counter()
        quality_by_id = {i: row["quality"] for i, row in enumerate(quality)}
        scoring = self.parameters.get("window_scoring")
        score_kwargs = {}
        if scoring is not None:
            anchors = [self.image_ids.index(name) for name in self.cell["native_ids"]]
            nodes, pairs = refined_scores(self.windows, quality_by_id, self.edges, anchors, scoring)
            score_kwargs = {"node_scores": nodes, "pair_scores": pairs}
            self.diagnostics.update(window_scoring=scoring, objective_scores={
                "nodes": [[i, value] for i, value in sorted(nodes.items())],
                "edges": [[i, j, value] for (i, j), value in sorted(pairs.items())]})
        solutions = solve_paths(self.windows, quality_by_id, self.edges,
                               min_matches=max(self.task.args.min_init_matches_count, self.task.args.min_match_count),
                               min_seed_matches=max(self.task.args.min_bootstrap_matches_count, self.task.args.min_match_count),
                               displacement_floor=self.task.min_displacement, num_kpts=self.task.args.num_kpts,
                               gate_edges=self.gate_edges, min_robust_matches=self.task.args.min_match_count,
                               **score_kwargs)
        solver_seconds = time.perf_counter() - solver_started
        selected = solutions[self.parameters["strategy"]]["indices"]
        self.diagnostics.update(candidate_pool_ids=self.image_ids[:self.next_size],
            candidate_pool_sha256=object_hash(self.image_ids[:self.next_size]),
            graph_sha256=object_hash(graph), shared_graph=graph, solutions=solutions,
            paired_selected_ids={name: [self.image_ids[i] for i in solutions[name]["indices"]] for name in STRATEGIES},
            selected_ids=[self.image_ids[i] for i in selected], selected_count=len(selected),
            graph_seconds=graph_seconds, paired_solver_seconds=solver_seconds,
            selection_seconds=time.perf_counter() - started, matched_pairs=len(self.edges))
        (self.workspace / "bootstrap-window.json").write_text(json.dumps(self.diagnostics, indent=2, allow_nan=False) + "\n")
        print(f"Window bootstrap: {self.parameters['strategy']}; selected={self.diagnostics['selected_ids']}; "
              f"greedy_score={solutions['window_greedy']['score']:.6f}; dp_score={solutions['window_dp']['score']:.6f}", flush=True)

        return self._initialize_selected(selected, frame_id, pbar)

    def _initialize_selected(self, selected, frame_id, pbar):
        """Run upstream reconstruction after a training-only membership decision."""
        # Delegate all DA3, MiniBA, Gaussian construction and initial optimization
        # to upstream. Only selected dictionaries enter its temporary shelf, so
        # no discarded prefix frame becomes an unrequested supplementary view.
        entries = [self.buffer[i] for i in selected]
        task = self.task
        task._recon_bootstrap_keyframe_dicts = entries[:-1].copy()
        task._recon_ordered_bootstrap = False
        original_select = task.try_bootstrap_from_shelf
        original_initialize = task.pose_initializer.initialize_bootstrap
        original_matcher = task.pose_initializer.matcher
        descriptor_indices = {id(entry["kpts"]): i for i, entry in enumerate(self.buffer)}

        def select_from_shelf(shelf, force=False):
            if [Path(e["info"]["name"]).stem for e in shelf] != self.diagnostics["selected_ids"]:
                raise RuntimeError("Native bootstrap membership differs from the chosen path.")
            return shelf, [e["kpts"] for e in shelf]

        def initialize(descriptors, keyframes, ordered):
            return original_initialize(descriptors, keyframes, True)

        def replay_match(first, second, rotation_idx, **kwargs):
            a, b = descriptor_indices[id(first)], descriptor_indices[id(second)]
            if rotation_idx != 0 or a >= b:
                raise RuntimeError("Unexpected initializer matching order.")
            result = self._match(a, b, **kwargs)
            expected = self.edges.get((a, b))
            if expected is not None and expected.count >= kwargs.get("min_match_count", 0):
                if result is None or len(result.kpts) != expected.count:
                    raise RuntimeError("Initializer matching differs from the frozen selection graph.")
            return result

        task.try_bootstrap_from_shelf = select_from_shelf
        task.pose_initializer.initialize_bootstrap = initialize
        task.pose_initializer.matcher = replay_match
        last = entries[-1]
        try:
            result = self.original_process(last["image"].cuda(), last["info"], last["kpts"], last["vpr_feature"], frame_id, pbar)
        finally:
            task.try_bootstrap_from_shelf = original_select
            task.pose_initializer.initialize_bootstrap = original_initialize
            task.pose_initializer.matcher = original_matcher
        if task._recon_bootstrap_keyframe_dicts is not None:
            raise RuntimeError("Frozen path failed native initialization; no policy-specific repair is permitted.")
        task._recon_ordered_bootstrap = True
        self.buffer.clear()
        self.edges.clear()
        self.gate_edges.clear()
        return result
