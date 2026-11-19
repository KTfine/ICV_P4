"""Training-only keyframe supplementation, selection and matched-step controls."""
from __future__ import annotations

from collections import Counter
import copy
import json
import math
from pathlib import Path
import random
import time

import numpy as np

from dataset import file_hash, object_hash
from methods.replay import pose_quality

STRATEGIES = ("chronological", "temporal_coverage", "pose_coverage", "quality_coverage")
MODES = ("off", "geometry", "keyframe_control")
VERSION = "post-map-coverage-keyframes-v2"

def camera(pose):
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("Camera poses must be finite 4x4 world-to-camera matrices.")
    rotation = pose[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-4) or np.linalg.det(rotation) <= 0:
        raise ValueError("Camera rotations must be proper orthogonal matrices.")
    return -rotation.T @ pose[:3, 3], rotation


def camera_span(poses):
    centres = np.asarray([camera(p)[0] for p in poses])
    if len(centres) < 2:
        return 0.0
    return float(np.linalg.norm(centres[:, None] - centres[None], axis=-1).max())


def pose_novelty(pose, anchors, span, translation_fraction, rotation_degrees):
    """Minimum scaled SE(3) distance; degenerate trajectories use rotation only."""
    centre, rotation = camera(pose)
    distances = []
    for anchor in anchors:
        other_centre, other_rotation = camera(anchor)
        translation = (np.linalg.norm(centre - other_centre) / (translation_fraction * span)
                       if span > 1e-10 else 0.0)
        cosine = np.clip((np.trace(rotation @ other_rotation.T) - 1) / 2, -1, 1)
        angle = float(np.degrees(np.arccos(cosine))) / rotation_degrees
        distances.append(float(np.hypot(translation, angle)))
    if not distances:
        raise ValueError("Novelty requires an existing native camera map.")
    return min(distances)


def quality_weight(quality, saturation):
    return quality["coverage"] * quality["inlier_ratio"] * min(1.0, quality["unique_inliers"] / saturation)


class SupplementSelector:
    def __init__(self, task, configuration, image_ids, native_ids, seed):
        self.parameters = configuration["adapter"]["keyframe_supplementation"]
        self.strategy = self.parameters["strategy"]
        self.ranks = {image_id: rank for rank, image_id in enumerate(image_ids)}
        self.selected = list(native_ids)
        self.remaining = [i for i in image_ids if i not in native_ids]
        self.poses, self.quality = {}, {}
        self.native_poses = {Path(k.info["name"]).stem: k.get_Rt().detach().cpu().tolist()
                             for k in task.scene_model.keyframes}
        self.span = camera_span(list(self.native_poses.values())) if self.is_pose_based else None
        self.diagnostics = {"strategy": self.strategy, "native_camera_span": self.span,
                            "prescan": None, "decisions": [], "stop_reason": None}
        if self.is_pose_based and self.remaining:
            from methods.replay import ObservationReplay
            parameters = copy.deepcopy(configuration["adapter"]["observation_replay"])
            parameters["enabled"] = True
            localizer = ObservationReplay(task, parameters, image_ids, seed)
            python_rng, numpy_rng = random.getstate(), np.random.get_state()
            task._part2_geometry_stage = "supplement_prescan"
            try:
                localizer.prepare()
            finally:
                task._part2_geometry_stage = "native"
            current_numpy = np.random.get_state()
            if (random.getstate() != python_rng or numpy_rng[0] != current_numpy[0]
                    or not np.array_equal(numpy_rng[1], current_numpy[1])
                    or numpy_rng[2:] != current_numpy[2:]):
                raise RuntimeError("Candidate localization advanced a global non-Torch RNG.")
            self.diagnostics["prescan"] = localizer.diagnostics
            for observation in localizer.observations:
                assessment = observation["audit"]
                image_id = assessment["image_id"]
                self.poses[image_id] = assessment["pose_w2c"]
                self.quality[image_id] = assessment
            # Localization does not train observations; release its cached RGBs.
            self.remaining = [i for i in self.remaining if i in self.poses]

    @property
    def is_pose_based(self):
        return self.strategy in ("pose_coverage", "quality_coverage")

    def choose(self):
        ranked = []
        anchors = [self.native_poses[i] if i in self.native_poses else self.poses[i]
                   for i in self.selected] if self.is_pose_based else []
        for image_id in self.remaining:
            details = {}
            if self.strategy == "chronological":
                score = -self.ranks[image_id]
            elif self.strategy == "temporal_coverage":
                score = min(abs(self.ranks[image_id] - self.ranks[i]) for i in self.selected)
            else:
                novelty = pose_novelty(self.poses[image_id], anchors, self.span,
                    self.parameters["translation_fraction"], self.parameters["rotation_degrees"])
                if novelty < 1.0:
                    continue
                weight = quality_weight(self.quality[image_id], self.parameters["inlier_saturation"])
                score = novelty * (weight if self.strategy == "quality_coverage" else 1.0)
                details = {"novelty": novelty, "quality_weight": weight}
            ranked.append((score, -self.ranks[image_id], image_id, details))
        if not ranked:
            self.diagnostics["stop_reason"] = "no_eligible_remaining_candidate"
            return None
        score, _, image_id, details = max(ranked, key=lambda item: item[:2])
        self.remaining.remove(image_id)
        self.diagnostics["decisions"].append({"image_id": image_id, "score": score, **details})
        return self.ranks[image_id], image_id

    def record(self, image_id, accepted):
        self.diagnostics["decisions"][-1]["accepted"] = bool(accepted)
        if accepted:
            self.selected.append(image_id)

    def current_novelty(self, pose, scene):
        current = {Path(k.info["name"]).stem: k.get_Rt().detach().cpu().tolist() for k in scene.keyframes}
        # Recompute the original cameras' span after BA to preserve gauge/scale.
        span = camera_span([current[i] for i in self.native_poses])
        return pose_novelty(pose.detach().cpu().tolist(), list(current.values()), span,
                            self.parameters["translation_fraction"], self.parameters["rotation_degrees"])


def configuration_signature(configuration):
    """Exclude only treatment and budget-source identity from pairing checks."""
    canonical = copy.deepcopy(configuration)
    control = canonical["adapter"]["keyframe_supplementation"]
    control.update(mode="off", source_round=0)
    return object_hash(canonical)


class KeyframeSupplementation:
    def __init__(self, task, configuration, image_ids, seed, workspace):
        self.task, self.configuration = task, configuration
        self.parameters = configuration["adapter"]["keyframe_supplementation"]
        self.image_ids, self.seed, self.workspace = list(image_ids), seed, Path(workspace)
        self.mode = self.parameters["mode"]
        self.phase, self.steps = "native", Counter()
        self.original_step = None
        self.extra_seconds = 0.0
        self.source = None
        self.diagnostics = {"version": VERSION, "mode": self.mode, "seed": seed,
            "strategy": self.parameters["strategy"],
            "native_registered_ids": [], "accepted_ids": [], "candidate_ids": [],
            "attempts": [], "pose_source": "approved_training_rgb_and_native_map_only"}

    def install_counter(self):
        self.original_step = self.task.scene_model.optimization_step

        def step(*args, **kwargs):
            result = self.original_step(*args, **kwargs)
            self.steps[self.phase] += 1
            return result

        self.counted_step = step
        self.task.scene_model.optimization_step = step

    def restore(self):
        if self.original_step is not None:
            self.task.scene_model.join_optimization_thread()
            self.task.scene_model.optimization_step = self.original_step

    def _identity(self):
        from runtime import implementation_hash
        return {"seed": self.seed, "input_ids": self.image_ids,
                "input_sha256": {Path(p).stem: file_hash(p) for p in self.task.dataset.image_paths},
                "configuration_sha256": configuration_signature(self.configuration),
                "implementation_sha256": implementation_hash(Path(__file__).resolve().parents[1]),
                "native_registered_ids": self.diagnostics["native_registered_ids"]}

    def _load_control(self):
        # Only a training-only sidecar is opened, never a result/evaluation file.
        source_round = self.parameters["source_round"]
        if source_round >= int(self.workspace.parents[1].name):
            raise ValueError("The matched control requires an earlier geometry round.")
        source = (self.workspace.parents[2] / str(source_round) / self.workspace.parent.name
                  / self.workspace.name / "supplementation.json")
        record = json.loads(source.read_text())
        if record["mode"] != "geometry" or record["version"] != VERSION:
            raise ValueError("The budget source must be a completed geometry treatment.")
        identity = self._identity()
        if any(record[key] != value for key, value in identity.items()):
            raise ValueError("The matched control differs from its source training identity.")
        if record["steps"].get("native", 0) != self.steps["native"]:
            raise ValueError("Native first-pass Gaussian budgets differ.")
        self.source = record
        self.diagnostics["budget_source"] = {"round": source_round, "sha256": file_hash(source)}

    def before_finalize(self, original_finalize, reconstruction_time):
        import torch
        scene = self.task.scene_model
        scene.join_optimization_thread()
        actual_inputs = [Path(p).stem for p in self.task.dataset.image_paths]
        if actual_inputs != self.image_ids:
            raise RuntimeError("Supplementation input membership/order changed.")
        registered = [Path(k.info["name"]).stem for k in scene.keyframes]
        if len(set(registered)) != len(registered) or not set(registered) <= set(self.image_ids):
            raise RuntimeError("Native keyframes must be unique approved training inputs.")
        self.diagnostics["native_registered_ids"] = registered
        self.diagnostics["native_poses_w2c"] = {Path(k.info["name"]).stem:
            k.get_Rt().detach().cpu().tolist() for k in scene.keyframes}
        self.diagnostics["candidate_ids"] = [i for i in self.image_ids if i not in registered]
        self.diagnostics["insertion_cap"] = max(1, math.floor(len(registered) * self.parameters["fraction"]))
        started = time.perf_counter()
        if self.mode == "geometry":
            self.phase = "geometry"
            self._supplement()
        elif self.mode == "keyframe_control":
            self._load_control()
            self.phase = "control_growth"
            scene.optimization_loop(self.source["steps"].get("geometry", 0))
        scene.join_optimization_thread()
        torch.cuda.synchronize()
        self.extra_seconds = time.perf_counter() - started
        self.diagnostics["supplement_seconds"] = self.extra_seconds
        final_ids = [Path(k.info["name"]).stem for k in scene.keyframes]
        if final_ids[:len(registered)] != registered or not set(final_ids) <= set(self.image_ids):
            raise RuntimeError("Supplementation removed/reordered native or added non-input keyframes.")
        if self.mode != "geometry" and final_ids != registered:
            raise RuntimeError("Control must not insert geometry keyframes.")
        self.diagnostics["final_registered_ids"] = final_ids
        self.phase = "finalization"
        return original_finalize(reconstruction_time + self.extra_seconds)

    def _supplement(self):
        import torch
        task, scene = self.task, self.task.scene_model
        selector = SupplementSelector(task, self.configuration, self.image_ids,
                                      self.diagnostics["native_registered_ids"], self.seed)
        self.diagnostics["selection"] = selector.diagnostics
        initializer = task.pose_initializer
        original_initialize, original_gather = initializer.initialize_incremental, initializer._gather_matches
        captured, quality = {}, {}

        def gather(*args, **kwargs):
            result = original_gather(*args, **kwargs)
            captured["matches"] = result
            return result

        def initialize(anchors, desc, index, force_add, is_test):
            captured.clear()
            result = original_initialize(anchors, desc, index, force_add, is_test)
            if force_add or is_test:
                # Keep the native loop-closure helper, not a forced insertion.
                return result
            pose, reason = result
            if pose is None:
                quality.update(accepted=False, reason=str(reason))
                return result
            xyz, pixels, camera_ids, query_ids = captured["matches"]
            assessment = pose_quality(xyz, pixels, query_ids, camera_ids, pose,
                initializer.f, initializer.centre, task.width, task.height,
                float(initializer.max_pnp_error), self.parameters["quality"])
            quality.update(assessment)
            quality["anchor_ids"] = [Path(k.info["name"]).stem for k in anchors]
            if not assessment["accepted"]:
                return None, "supplement_" + assessment["reason"]
            if selector.is_pose_based:
                novelty = selector.current_novelty(pose, scene)
                quality["current_map_novelty"] = novelty
                if novelty < 1.0:
                    quality.update(accepted=False, reason="near_existing_camera")
                    return None, "supplement_near_existing_camera"
            return result

        initializer.initialize_incremental, initializer._gather_matches = initialize, gather
        task._part2_geometry_stage = "supplement"
        try:
            while len(self.diagnostics["accepted_ids"]) < self.diagnostics["insertion_cap"]:
                chosen = selector.choose()
                if chosen is None:
                    break
                input_index, image_id = chosen
                quality.clear()
                transient = len(scene.keyframes)
                saved_matches = [k.desc_kpts.matches.get(transient) for k in scene.keyframes]
                image, info = task.dataset[input_index]
                info = dict(info)
                if info["is_test"] or "Rt" in info or "focal" in info or Path(info["name"]).stem != image_id:
                    raise RuntimeError("Supplementation requires the approved training RGB, without poses.")
                info["need_in_between"] = False
                added = False
                try:
                    with torch.no_grad():
                        desc = task.detector(image)
                        mask = task._keypoint_valid_mask(image, info.get("mask"))
                        if mask is not None:
                            desc.invalidate_masked(mask.to(image.device))
                        feature = task.vpr_model(image)
                    # Geometry helpers manage their own no-grad scopes. The
                    # native incremental path also performs Gaussian backward
                    # passes, so it must not inherit the feature-only scope.
                    initializer.f = scene.f
                    added, reason = task.incremental_recons(image, info, desc, feature,
                        task._recon_kf_stats, task._recon_runtimes, scene.f, transient, force_add=False)
                finally:
                    # If native insertion raised after mutating geometry, the
                    # whole run is invalid. Preserve its original exception.
                    if not added and len(scene.keyframes) == transient:
                        for keyframe, previous in zip(scene.keyframes, saved_matches, strict=True):
                            if previous is None:
                                keyframe.desc_kpts.matches.pop(transient, None)
                            else:
                                keyframe.desc_kpts.matches[transient] = previous
                self.diagnostics["attempts"].append({"image_id": image_id, "accepted": bool(added),
                    "reason": "accepted" if added else str(reason), "pose_quality": dict(quality)})
                if added:
                    self.diagnostics["accepted_ids"].append(image_id)
                selector.record(image_id, added)
                print(f"Keyframe supplementation: {image_id}; accepted={bool(added)}; "
                      f"total_added={len(self.diagnostics['accepted_ids'])}; reason={reason}", flush=True)
        finally:
            initializer.initialize_incremental, initializer._gather_matches = original_initialize, original_gather
            task._part2_geometry_stage = "native"
        if len(self.diagnostics["accepted_ids"]) == self.diagnostics["insertion_cap"]:
            selector.diagnostics["stop_reason"] = "insertion_cap_reached"

    def run_finetuning(self, observations, original_finetuning, reconstruction_time):
        scene = self.task.scene_model
        epochs = max(self.task.args.save_at_finetune_epoch, default=0)
        original_epoch = scene.finetune_epoch
        epoch_count = 0
        extra_budget = 0
        if self.mode == "keyframe_control":
            extra_budget = self.source["steps"].get("finetuning", 0) - epochs * len(scene.keyframes)
            if extra_budget < 0 or (not epochs and extra_budget):
                raise RuntimeError("Invalid matched fine-tuning budget.")

        def epoch():
            nonlocal epoch_count
            result = original_epoch()
            extra = ((epoch_count + 1) * extra_budget // epochs - epoch_count * extra_budget // epochs)
            epoch_count += 1
            self.phase = "control_finetuning"
            try:
                for _ in range(extra):
                    # Bypass ObservationReplay's native-budget counter only.
                    # The actual native optimizer and total-step counter still run.
                    self.counted_step(finetuning=True)
            finally:
                self.phase = "finetuning"
            return result

        self.phase = "finetuning"
        if self.mode == "keyframe_control":
            scene.finetune_epoch = epoch
        try:
            result = observations.run(original_finetuning, reconstruction_time + self.extra_seconds)
        finally:
            scene.finetune_epoch = original_epoch
        if self.mode == "keyframe_control" and (epoch_count != epochs or self.steps["control_finetuning"] != extra_budget):
            raise RuntimeError("Actual matched fine-tuning steps differ from their frozen budget.")
        if self.source is not None and sum(self.steps.values()) != sum(self.source["steps"].values()):
            raise RuntimeError("B/C total Gaussian-step counts differ.")
        self.diagnostics["steps"] = dict(self.steps)
        self.diagnostics["total_gaussian_steps"] = sum(self.steps.values())
        # Written only after successful training and checkpoint save, before evaluation.
        from storage import write_json
        write_json(self.workspace / "supplementation.json", {**self.diagnostics, **self._identity()})
        return result
