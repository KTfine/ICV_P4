"""Training-only multi-candidate geometry reranking with native-membership fallback.

This is an experimental project policy, not an upstream i3dgs option. Feature
holdouts diagnose BA consistency; their RGBs still enter DA3 and track building,
so they are not independent held-out images or ground-truth geometry.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time

from dataset import object_hash
from methods.window_selection import WindowBootstrap, refined_scores, solve_paths

VERSION = "training-geometry-rerank-v1"
STRATEGY = "geometry_rerank"
DEFAULTS = {
    "mode": "guarded", "score_margin": 0.05, "coverage_tolerance": 0.03125,
    "support_tolerance": 0.05, "holdout_error_tolerance": 0.05,
    "holdout_error_slack_px": 0.25, "min_positive_fraction": 0.95,
    "min_holdout_observations": 100, "min_usable_tracks": 200,
    "reprojection_threshold_px": 4.0, "min_angle_degrees": 1.0,
    "perturbation_sigma_px": 0.25, "max_rotation_change_degrees": 1.0,
    "max_focal_relative_change": 0.05, "max_baseline_relative_change": 0.10,
}


def resolve_geometry(parameters):
    if set(parameters) != set(DEFAULTS) or parameters["mode"] not in ("guarded", "native_control"):
        raise ValueError("Unknown geometry-reranking fields or mode.")
    for name, value in parameters.items():
        if name == "mode":
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Geometry parameter {name} must be finite and positive.")
        if name in ("min_holdout_observations", "min_usable_tracks") and type(value) is not int:
            raise ValueError(f"Geometry parameter {name} must be an integer.")
    for name in ("coverage_tolerance", "support_tolerance", "min_positive_fraction"):
        if parameters[name] >= 1:
            raise ValueError(f"Geometry parameter {name} must be below one.")
    return {**parameters, "version": VERSION,
            "candidates": "native;legacy_and_reliability_greedy_dp;two_best_single_replacements;their_pair",
            "max_candidates": 8, "holdout": "image_id_and_feature_index_sha256_mod_5_equals_zero",
            "holdout_scope": "globally_excluded_feature_observations_from_diagnostic_BA_only",
            "diagnostic_seed": 42, "diagnostic_ba_iterations": "same_as_native_bootstrap",
            "score": "geometric_mean(usable_track_fraction,holdout_inlier_fraction,mean_inlier_coverage,stability)",
            "stability": "exp(-(rotation_degrees/1+focal_relative_change/0.05+baseline_relative_change/0.10)/3)",
            "fallback": "native_membership_with_shared_window_adapter_not_bitwise_native_execution"}


def choose_candidate(records, parameters):
    """Apply frozen guards without consulting image IDs, datasets or rendering."""
    native = records[0]
    if native["label"] != "native":
        raise ValueError("The first diagnostic must be the native membership.")
    decisions = []
    for record in records:
        m, b = record.get("metrics"), native.get("metrics")
        reasons = []
        if m is None or b is None:
            reasons.append("missing_geometry_diagnostics")
        else:
            conditions = {
                "insufficient_holdout_observations": m["holdout_count"] >= parameters["min_holdout_observations"],
                "insufficient_usable_tracks": m["usable_track_count"] >= parameters["min_usable_tracks"],
                "positive_depth_regression": m["positive_fraction"] >= max(parameters["min_positive_fraction"], b["positive_fraction"] - .01),
                "mean_coverage_regression": m["mean_coverage"] >= b["mean_coverage"] - parameters["coverage_tolerance"],
                "minimum_camera_coverage_regression": m["min_coverage"] >= b["min_coverage"] - parameters["coverage_tolerance"],
                "track_support_regression": m["usable_track_fraction"] >= b["usable_track_fraction"] * (1 - parameters["support_tolerance"]),
                "holdout_inlier_regression": m["holdout_inlier_fraction"] >= b["holdout_inlier_fraction"] - parameters["support_tolerance"],
                "holdout_error_regression": m["holdout_median_error_px"] <= b["holdout_median_error_px"] * (1 + parameters["holdout_error_tolerance"]) + parameters["holdout_error_slack_px"],
                "rotation_instability": m["rotation_change_degrees"] <= parameters["max_rotation_change_degrees"],
                "focal_instability": m["focal_relative_change"] <= parameters["max_focal_relative_change"],
                "baseline_instability": m["baseline_relative_change"] <= parameters["max_baseline_relative_change"],
                "insufficient_score_gain": (m["score"] > b["score"]
                                            and m["score"] >= b["score"] * (1 + parameters["score_margin"])),
            }
            reasons = [name for name, passed in conditions.items() if not passed]
        decisions.append({"label": record["label"], "eligible": not reasons, "rejections": reasons})
    eligible = [i for i, decision in enumerate(decisions) if i and decision["eligible"]]
    selected = min(eligible, key=lambda i: (-records[i]["metrics"]["score"], records[i]["indices"])) if eligible else 0
    if parameters["mode"] == "native_control":
        selected = 0
    return selected, decisions


def geometry_metrics(Rts, f, xyz, uvs, valid, heldout, retained, width, height, centre, perturbed, parameters):
    """Measure estimated geometry, including all reserved observations, on GPU."""
    import torch
    if not all(torch.isfinite(t).all() for t in (Rts, f, xyz, perturbed[0], perturbed[1])) or f.item() <= 0:
        raise ValueError("Nonfinite or invalid diagnostic geometry.")
    cameras = (Rts[:, :3, :3] @ xyz.T).permute(2, 0, 1) + Rts[:, :3, 3][None]
    depth = cameras[..., 2]
    projected = cameras[..., :2] / depth.clamp_min(1e-8)[..., None] * f.reshape(1, 1, 1) + centre
    errors = torch.linalg.vector_norm(projected - uvs, dim=-1)
    active = valid & retained[:, None]
    positive = depth > 1e-6
    inliers = active & positive & (errors <= parameters["reprojection_threshold_px"])
    reserved = heldout & active
    if not reserved.any() or not active.any():
        raise ValueError("No retained held-out feature observations.")
    # A behind-camera or nonfinite held-out prediction is an error, not dropped.
    reserved_errors = torch.where(positive & torch.isfinite(errors), errors, torch.full_like(errors, 1e6))[reserved]
    centers = -(Rts[:, :3, :3].transpose(1, 2) @ Rts[:, :3, 3, None]).squeeze(-1)
    rays = torch.nn.functional.normalize(xyz[:, None] - centers[None], dim=-1)
    cosines = (rays[:, :, None] * rays[:, None, :]).sum(-1).clamp(-1, 1)
    pairs = inliers[:, :, None] & inliers[:, None, :]
    angles = torch.rad2deg(torch.acos(cosines)).masked_fill(~pairs, 0).amax(dim=(1, 2))
    usable = retained & (inliers.sum(-1) >= 3) & (angles >= parameters["min_angle_degrees"])
    coverage = []
    for camera in range(Rts.shape[0]):
        points = uvs[inliers[:, camera], camera]
        bins = (points / points.new_tensor([width, height]) * 8).floor().long().clamp(0, 7)
        coverage.append(torch.unique(bins[:, 0] + 8 * bins[:, 1]).numel() / 64)
    other_Rts, other_f = perturbed
    # Compare relative rotations and scale-normalized pairwise distances, avoiding
    # false instability from an arbitrary global similarity gauge.
    rel = Rts[:, :3, :3] @ Rts[0, :3, :3].T
    rel_other = other_Rts[:, :3, :3] @ other_Rts[0, :3, :3].T
    trace = (rel.double() * rel_other.double()).sum(dim=(1, 2))
    rotation_change = float(torch.rad2deg(torch.acos(((trace - 1) / 2).clamp(-1, 1))).median())
    other_centers = -(other_Rts[:, :3, :3].transpose(1, 2) @ other_Rts[:, :3, 3, None]).squeeze(-1)
    distances, other_distances = torch.pdist(centers), torch.pdist(other_centers)
    baseline_change = float((distances / distances.mean().clamp_min(1e-8) - other_distances / other_distances.mean().clamp_min(1e-8)).abs().mean())
    focal_change = float((other_f - f).abs() / f.abs().clamp_min(1e-8))
    stability = math.exp(-(rotation_change + focal_change / .05 + baseline_change / .10) / 3)
    metrics = {
        "tracks_with_two_views": int((valid.sum(-1) >= 2).sum()),
        "tracks_with_three_views": int((valid.sum(-1) >= 3).sum()),
        "retained_tracks": int(retained.sum()), "holdout_count": int(reserved.sum()),
        "usable_track_count": int(usable.sum()), "usable_track_fraction": float(usable.float().mean()),
        "positive_fraction": float(positive[active].float().mean()),
        "median_max_triangulation_angle_degrees": float(angles[retained].median()),
        "holdout_median_error_px": float(reserved_errors.median()),
        "holdout_p90_error_px": float(torch.quantile(reserved_errors, .9)),
        "holdout_inlier_fraction": float(inliers[reserved].float().mean()),
        "mean_coverage": sum(coverage) / len(coverage), "min_coverage": min(coverage),
        "camera_coverage": coverage, "focal_px": float(f),
        "rotation_change_degrees": rotation_change, "focal_relative_change": focal_change,
        "baseline_relative_change": baseline_change, "stability": stability,
    }
    metrics["score"] = math.prod(metrics[k] for k in ("usable_track_fraction", "holdout_inlier_fraction", "mean_coverage", "stability")) ** .25
    if any(not math.isfinite(v) for v in metrics.values() if isinstance(v, (int, float))):
        raise ValueError("Nonfinite diagnostic metrics.")
    return metrics


class GeometryBootstrap(WindowBootstrap):
    """Evaluate small initializations sequentially; fully train only the winner."""

    def _candidates(self, quality):
        anchors = [self.image_ids.index(name) for name in self.cell["native_ids"]]
        candidates = [{"label": "native", "indices": anchors}]
        q = {i: row["quality"] for i, row in enumerate(quality)}
        kwargs = dict(min_matches=max(self.task.args.min_init_matches_count, self.task.args.min_match_count),
                      min_seed_matches=max(self.task.args.min_bootstrap_matches_count, self.task.args.min_match_count),
                      displacement_floor=self.task.min_displacement, num_kpts=self.task.args.num_kpts,
                      gate_edges=self.gate_edges, min_robust_matches=self.task.args.min_match_count)
        reliability = {"quality_weight": .1, "anchor_weight": 0., "inlier_saturation": 800}
        nodes, pairs = refined_scores(self.windows, q, self.edges, anchors, reliability)
        for profile, scores in (("legacy", {}), ("reliability", {"node_scores": nodes, "pair_scores": pairs})):
            try:
                solutions = solve_paths(self.windows, q, self.edges, **kwargs, **scores)
            except ValueError as error:
                if not str(error).startswith("No complete path"):
                    raise
                continue
            for strategy in ("window_greedy", "window_dp"):
                candidates.append({"label": f"{profile}_{strategy}", "indices": solutions[strategy]["indices"]})

        def feasible(path):
            return all(self.gate_edges[a, b].count >= (kwargs["min_seed_matches"] if i == 0 else kwargs["min_matches"])
                       and self.gate_edges[a, b].displacement > kwargs["displacement_floor"]
                       and self.edges[a, b].count >= kwargs["min_robust_matches"]
                       for i, (a, b) in enumerate(zip(path, path[1:])))

        def value(path):
            return sum(nodes[i] for i in path) + sum(pairs[a, b] for a, b in zip(path, path[1:]))

        replacements = []
        for layer, window in enumerate(self.windows[1:], 1):
            for index in window:
                if index == anchors[layer]:
                    continue
                path = anchors.copy()
                path[layer] = index
                if feasible(path):
                    replacements.append((value(path), layer, path))
        replacements.sort(key=lambda item: (-item[0], item[2]))
        best = []
        for score, layer, path in replacements:
            if layer not in [item[1] for item in best]:
                best.append((score, layer, path))
            if len(best) == 2:
                break
        for rank, (_, _, path) in enumerate(best):
            candidates.append({"label": f"single_replacement_{rank + 1}", "indices": path})
        if len(best) == 2:
            combined = anchors.copy()
            for _, layer, path in best:
                combined[layer] = path[layer]
            if feasible(combined):
                candidates.append({"label": "paired_replacement", "indices": combined})
        unique = {}
        for candidate in candidates:
            unique.setdefault(tuple(candidate["indices"]), candidate)
        return list(unique.values())

    def _probe(self, candidate, solver):
        import numpy as np
        import torch
        from poses.feature_detector import DescribedKeypoints
        from poses.pose_initializer import PoseInitializer

        selected = candidate["indices"]
        # Fresh mutable descriptor/BA state for each candidate; frozen networks
        # are shared sequentially. No candidate's points or matches reach training.
        descriptors = [DescribedKeypoints(self.buffer[i]["kpts"].kpts.clone(),
                                         self.buffer[i]["kpts"].full_feats.clone()) for i in selected]
        entries = [{**self.buffer[i], "info": copy.deepcopy(self.buffer[i]["info"]), "kpts": desc}
                   for i, desc in zip(selected, descriptors)]
        probe = copy.copy(self.task.pose_initializer)
        for name in ("_bp_idx_occ", "_bp_sel_mask", "_bp_all_aligned"):
            setattr(probe, name, getattr(probe, name).clone())
        probe._bp_aligned = torch.arange(probe.num_pts_miniba_bootstrap // len(selected), device="cuda")
        indices = {id(d): i for i, d in zip(selected, descriptors)}
        captured = {}
        parameters = self.parameters["geometry"]

        def match(first, second, rotation_idx, **kwargs):
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(self._pair_seed(indices[id(first)], indices[id(second)]))
                return self.task.matcher(first, second, rotation_idx, **kwargs)

        def build_problem(*args):
            uvs, cams, feature_ids = PoseInitializer.build_problem(probe, *args)
            valid = (uvs >= 0).all(-1) & (feature_ids >= 0)
            heldout = torch.zeros_like(valid)
            for column, index in enumerate(selected):
                # A feature is excluded from every duplicate track occurrence.
                buckets = [int.from_bytes(hashlib.sha256(f"{self.seed}:{self.image_ids[index]}:{j}".encode()).digest()[:4], "big") % 5 == 0
                           for j in range(descriptors[column].num_kpts)]
                table = torch.tensor(buckets, device="cuda", dtype=torch.bool)
                heldout[:, column] = table[feature_ids[:, column].long().clamp_min(0)] & valid[:, column]
            fitting = valid & ~heldout
            retained = fitting.sum(-1) >= 2
            fitting &= retained[:, None]
            captured.update(uvs=uvs.clone(), valid=valid, heldout=heldout, retained=retained)
            train_uvs, train_cams, train_ids = uvs.clone(), cams.clone(), feature_ids.clone()
            train_uvs[~fitting] = -1
            train_cams[~fitting] = -1
            train_ids[~fitting] = -1
            # Original depth-based xyz initialization now also uses fitting UVs only.
            return train_uvs, train_cams, train_ids

        def miniba(Rts, f, xyz, centre, uvs, cams):
            originals = [tensor.clone() for tensor in (Rts, f, xyz, centre, uvs, cams)]
            result = tuple(value.clone() if torch.is_tensor(value) else value for value in solver(*originals))
            noisy = originals[4] + torch.randn_like(originals[4]) * parameters["perturbation_sigma_px"]
            noisy[(originals[4] < 0).any(-1)] = -1
            second = solver(*originals[:4], noisy, originals[5])
            captured["metrics"] = geometry_metrics(result[0], result[1], result[2], captured["uvs"],
                captured["valid"], captured["heldout"], captured["retained"], self.task.width,
                self.task.height, centre, (second[0], second[1]), parameters)
            return result

        probe.matcher, probe.build_problem, probe.miniba_bootstrap = match, build_problem, miniba
        py_state, np_state = random.getstate(), np.random.get_state()
        started = time.perf_counter()
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(self.seed)
                random.seed(self.seed)
                np.random.seed(self.seed)
                with torch.no_grad():
                    result = PoseInitializer.initialize_bootstrap(probe, descriptors, entries, True)
                if result[0] is None:
                    raise ValueError("Disconnected diagnostic match graph.")
            return {**candidate, "metrics": captured["metrics"], "seconds": time.perf_counter() - started}
        except ValueError as error:
            return {**candidate, "metrics": None, "failure": str(error), "seconds": time.perf_counter() - started}
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
            probe.matcher = probe.build_problem = probe.miniba_bootstrap = None

    def process(self, image, info, desc_kpts, vpr_feature, frame_id, pbar):
        import torch
        from poses.mini_ba import MiniBA
        if frame_id != len(self.buffer) or Path(info["name"]).stem != self.image_ids[frame_id]:
            raise RuntimeError("Geometry reranking requires the frozen training order.")
        if info["is_test"] or "Rt" in info or "focal" in info:
            raise RuntimeError("Only training RGB may enter geometry reranking.")
        self.buffer.append({"image": image.cpu(), "info": info, "kpts": desc_kpts, "vpr_feature": vpr_feature})
        if len(self.buffer) < self.next_size:
            self._update_progress(pbar, frame_id)
            return True
        started = time.perf_counter()
        quality = self._quality()
        self._graph()
        graph = {"windows": self.windows, "quality": quality,
                 "edges": [[i, j, e.count, e.displacement, e.coverage] for (i, j), e in sorted(self.edges.items())],
                 "gate_edges": [[i, j, e.count, e.displacement, e.coverage] for (i, j), e in sorted(self.gate_edges.items())]}
        (self.workspace / "bootstrap-graph.json").write_text(json.dumps(graph, indent=2, allow_nan=False) + "\n")
        candidates = self._candidates(quality)
        if len(candidates) > self.parameters["geometry"]["max_candidates"]:
            raise RuntimeError("Geometry candidate budget exceeded.")
        count = len(candidates[0]["indices"])
        # One extra small BA workspace, reused sequentially; no extra 3DGS models.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(self.seed)
            solver = MiniBA(count, self.task.args.num_pts_miniba_bootstrap, count,
                           optimize_focal=not self.task.args.fix_focal, optimize_3Dpts=True,
                           make_cuda_graph=True, outlier_mad_scale=5.,
                           outlier_threshold=20 * self.task.pose_initializer.max_pnp_error,
                           iters=self.task.args.iters_miniba_bootstrap)
        records = []
        for candidate in candidates:
            record = self._probe(candidate, solver)
            record["image_ids"] = [self.image_ids[i] for i in candidate["indices"]]
            records.append(record)
            score = record["metrics"]["score"] if record["metrics"] else None
            print(f"Geometry diagnostic: {candidate['label']}; score={score}; images={record['image_ids']}", flush=True)
        del solver
        selected_index, decisions = choose_candidate(records, self.parameters["geometry"])
        selected = records[selected_index]["indices"]
        self.diagnostics.update(version=VERSION, geometry=self.parameters["geometry"],
            candidate_pool_ids=self.image_ids[:self.next_size], candidate_pool_sha256=object_hash(self.image_ids[:self.next_size]),
            graph_sha256=object_hash(graph), candidates=records, decisions=decisions,
            selected_label=records[selected_index]["label"], selected_ids=[self.image_ids[i] for i in selected],
            selected_count=len(selected), native_membership_retained=selected_index == 0,
            selection_seconds=time.perf_counter() - started, matched_pairs=len(self.edges))
        (self.workspace / "bootstrap-geometry.json").write_text(json.dumps(self.diagnostics, indent=2, allow_nan=False) + "\n")
        print(f"Geometry bootstrap: selected={self.diagnostics['selected_label']}; images={self.diagnostics['selected_ids']}", flush=True)
        return self._initialize_selected(selected, frame_id, pbar)
