"""Optional training-only observation replay after native map construction.

This project ablation localizes unregistered inputs against the fixed native
map. Accepted views supply photometric supervision using either fixed-budget
replacement or additional random epochs. They never become geometry keyframes
or alignment anchors. A matched-step keyframe-only control is also available.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import time


def replay_slot(step, total_steps, fraction, observation_count):
    """Replace a fixed fraction of steps; spread observations over input order."""
    budget = math.floor(total_steps * fraction)
    previous, current = math.floor(step * fraction), math.floor((step + 1) * fraction)
    if not observation_count or not budget or current == previous:
        return None
    return min(observation_count - 1, int((previous + 0.5) * observation_count / budget))


def extra_epoch_due(epoch, fraction):
    """Evenly schedule floor(epochs * fraction) additions; epoch is one-based."""
    return math.floor(epoch * fraction) > math.floor((epoch - 1) * fraction)


def pose_quality(xyz, pixels, query_ids, anchor_ids, pose, focal, centre,
                 width, height, error_threshold, parameters):
    """Verify PnP on unique query features, not duplicated multi-view matches."""
    import torch
    if not torch.isfinite(pose).all():
        return {"accepted": False, "reason": "nonfinite_pose"}
    rotation = pose[:3, :3]
    if not torch.allclose(rotation.T @ rotation, torch.eye(3, device=pose.device), atol=2e-4):
        return {"accepted": False, "reason": "invalid_rotation"}
    if not torch.isclose(torch.det(rotation), pose.new_tensor(1.0), atol=2e-4):
        return {"accepted": False, "reason": "invalid_rotation"}
    camera = xyz @ rotation.T + pose[:3, 3]
    projected = camera[:, :2] / camera[:, 2:].clamp_min(1e-9) * focal + centre
    errors = (projected - pixels).norm(dim=-1)
    valid = torch.isfinite(errors) & (camera[:, 2] > 0) & (errors <= error_threshold)
    # Count each query feature once, choosing its best consistent correspondence.
    good = valid.nonzero(as_tuple=True)[0]
    unique_total = int(torch.unique(query_ids).numel())
    if not good.numel():
        return {"accepted": False, "reason": "no_reprojection_inliers", "unique_matches": unique_total}
    ordered = good[errors[good].argsort()]
    seen, best = set(), []
    for index, feature_id in zip(ordered.tolist(), query_ids[ordered].tolist()):
        if feature_id not in seen:
            seen.add(feature_id)
            best.append(index)
    best = torch.tensor(best, device=pose.device)
    bins = (pixels[best] / pixels.new_tensor([width, height]) * 8).floor().long().clamp(0, 7)
    coverage = float(torch.unique(bins[:, 0] + 8 * bins[:, 1]).numel() / 64)
    support = {str(int(anchor)): int(torch.unique(query_ids[valid & (anchor_ids == anchor)]).numel())
               for anchor in torch.unique(anchor_ids[valid]).tolist()}
    supported_views = sum(count >= parameters["min_support_inliers"] for count in support.values())
    median_error = float(errors[best].median())
    metrics = {"unique_matches": unique_total, "unique_inliers": len(best),
               "inlier_ratio": len(best) / max(1, unique_total), "coverage": coverage,
               "median_error_px": median_error, "error_threshold_px": error_threshold,
               "supported_views": supported_views, "support_inliers": support}
    checks = [(len(best) >= parameters["min_inliers"], "few_unique_inliers"),
              (metrics["inlier_ratio"] >= parameters["min_inlier_ratio"], "low_inlier_ratio"),
              (coverage >= parameters["min_coverage"], "low_image_coverage"),
              (supported_views >= parameters["min_support_views"], "few_support_views"),
              (median_error <= error_threshold * parameters["median_error_ratio"], "high_median_error")]
    reason = next((reason for passed, reason in checks if not passed), "accepted")
    return {"accepted": reason == "accepted", "reason": reason, **metrics}


class ObservationReplay:
    def __init__(self, task, parameters, image_ids, seed):
        self.task, self.parameters = task, parameters
        self.image_ids, self.seed = list(image_ids), seed
        self.observations = []
        self.steps = 0
        self.diagnostics = {"enabled": parameters["enabled"], "policy_version": parameters["policy_version"],
                            "candidate_ids": [], "accepted_ids": [], "used_ids": [], "attempts": [],
                            "localization_seconds": 0.0, "original_steps": 0, "observation_steps": 0,
                            "pose_source": "training_rgb_and_native_map_only",
                            "geometry_keyframes_added": 0, "alignment_support_changed": False}

    def _seed_for(self, image_id):
        payload = f"observation-replay:{self.seed}:{image_id}".encode()
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**31)

    def _localize(self, image, desc, image_id):
        import torch
        scene, initializer = self.task.scene_model, self.task.pose_initializer
        feature = self.task.vpr_model(image)
        count = self.task.args.num_prev_keyframes_miniba_incr
        # Reuse native VPR, robust matching, PnP-RANSAC and pose-only MiniBA.
        # No loop closure, parallax-driven insertion, joint BA or map mutation.
        candidates, rotations, matches = scene._select_candidate_keyframes(feature, count, desc)
        indices = scene._match_candidates(desc, candidates, rotations, matches, count)
        anchors = [scene.keyframes[index] for index in indices]
        if len(anchors) < self.parameters["min_support_views"]:
            return None, {"accepted": False, "reason": "few_matched_anchors"}
        xyz, pixels, camera_ids, query_ids = initializer._gather_matches(anchors, desc, False)
        if xyz is None or torch.unique(query_ids).numel() < self.parameters["min_inliers"]:
            return None, {"accepted": False, "reason": "few_3d_correspondences"}
        pose, _, _, _, native_mask = initializer._estimate_pose(
            xyz, pixels, camera_ids, query_ids, anchors, len(scene.keyframes), False)
        if pose is None:
            return None, {"accepted": False, "reason": str(native_mask)}
        if int(native_mask.sum()) <= self.task.args.min_num_inliers:
            return None, {"accepted": False, "reason": "native_miniba_inliers"}
        quality = pose_quality(xyz, pixels, query_ids, camera_ids, pose,
                               initializer.f, initializer.centre, self.task.width, self.task.height,
                               float(initializer.max_pnp_error), self.parameters)
        quality["anchor_ids"] = [Path(anchor.info["name"]).stem for anchor in anchors]
        return pose.detach().clone() if quality["accepted"] else None, quality

    def prepare(self):
        import torch
        scene = self.task.scene_model
        registered = [Path(k.info["name"]).stem for k in scene.keyframes]
        if not set(registered) <= set(self.image_ids):
            raise RuntimeError("Native map contains a non-training image.")
        actual_inputs = [Path(p).stem for p in self.task.dataset.image_paths]
        if actual_inputs != self.image_ids:
            raise RuntimeError("Observation replay received different training membership/order.")
        candidates = [i for i, image_id in enumerate(self.image_ids) if image_id not in registered]
        self.diagnostics["candidate_ids"] = [self.image_ids[i] for i in candidates]
        self.diagnostics["native_registered_ids"] = registered
        self.diagnostics["native_keyframe_count"] = len(registered)
        self.total_steps = max(self.task.args.save_at_finetune_epoch, default=0) * len(registered)
        self.diagnostics["total_finetune_budget"] = self.total_steps
        if not self.parameters["enabled"] or not candidates or not self.total_steps:
            return
        started = time.perf_counter()
        original_poses = torch.stack([k.get_Rt().detach().clone() for k in scene.keyframes])
        landmark_count = scene.ba_problem.size
        # Unused torch.empty capacity is not map state and may contain NaNs.
        original_landmarks = scene.ba_problem.landmarks[:landmark_count].detach().clone()
        original_focal = scene.f.detach().clone()
        original_gs_rng = scene.gs_rng.get_state().clone()
        initializer_focal = self.task.pose_initializer.f
        transient_index = len(scene.keyframes)
        saved_matches = [k.desc_kpts.matches.get(transient_index) for k in scene.keyframes]
        try:
            self.task.pose_initializer.f = scene.f.detach().clone()
            # Localization cannot advance the reconstruction/fine-tuning RNG streams.
            with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                for ordinal, input_index in enumerate(candidates):
                    image_id = self.image_ids[input_index]
                    torch.manual_seed(self._seed_for(image_id))
                    image, info = self.task.dataset[input_index]
                    if info["is_test"] or "Rt" in info or "focal" in info:
                        raise RuntimeError("Observation localization must receive training RGB only.")
                    desc = self.task.detector(image)
                    mask = self.task._keypoint_valid_mask(image, info.get("mask"))
                    if mask is not None:
                        desc.invalidate_masked(mask.to(image.device))
                    try:
                        pose, quality = self._localize(image, desc, image_id)
                    finally:
                        for keyframe, previous in zip(scene.keyframes, saved_matches):
                            if previous is None:
                                keyframe.desc_kpts.matches.pop(transient_index, None)
                            else:
                                keyframe.desc_kpts.matches[transient_index] = previous
                    attempt = {"image_id": image_id, **quality, "training_steps": 0}
                    if pose is not None:
                        attempt["pose_w2c"] = pose.cpu().tolist()
                        self.observations.append({"image": image[0].cpu(), "pose": pose,
                            "mask": mask.cpu() if mask is not None else None, "audit": attempt})
                    self.diagnostics["attempts"].append(attempt)
                    if (ordinal + 1) % 40 == 0 or ordinal + 1 == len(candidates):
                        print(f"Observation localization: {ordinal + 1}/{len(candidates)}; "
                              f"accepted={len(self.observations)}", flush=True)
        finally:
            self.task.pose_initializer.f = initializer_focal
        if (registered != [Path(k.info["name"]).stem for k in scene.keyframes]
                or not torch.equal(original_poses, torch.stack([k.get_Rt().detach() for k in scene.keyframes]))
                or scene.ba_problem.size != landmark_count
                or not torch.equal(original_landmarks, scene.ba_problem.landmarks[:landmark_count])
                or not torch.equal(original_focal, scene.f)
                or not torch.equal(original_gs_rng, scene.gs_rng.get_state())):
            raise RuntimeError("Observation localization changed native geometry or the Gaussian RNG.")
        torch.cuda.synchronize()
        self.diagnostics["localization_seconds"] = time.perf_counter() - started
        self.diagnostics["accepted_ids"] = [o["audit"]["image_id"] for o in self.observations]
        self.diagnostics["native_geometry_unchanged_by_localization"] = True

    def observation_step(self, observation):
        import torch
        from fused_ssim import fused_ssim
        scene = self.task.scene_model
        with scene._scene_mutation_lock():
            scene.gaussian_optimizer.zero_grad()
            rendered = scene.render(scene.width, scene.height, observation["pose"].T.contiguous(), 1.0,
                                    bg=torch.rand(3, device="cuda", generator=scene.gs_rng))
            # Identity exposure compensation has the same clamp as native training.
            predicted = rendered["render"].clamp(0, 1)
            target = observation["image"].to("cuda", non_blocking=True)
            if observation["mask"] is not None:
                mask = observation["mask"].to("cuda", non_blocking=True)
                predicted, target = predicted * mask, target * mask
            loss = ((1 - scene.lambda_dssim) * (predicted - target).abs().mean()
                    + scene.lambda_dssim * (1 - fused_ssim(predicted[None], target[None])))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite observation photometric loss.")
            loss.backward()
            scene.gaussian_optimizer.step(rendered["visibility_filter"], scene.hierarchy.active_gaussians_count)
        observation["audit"]["training_steps"] += 1

    def run(self, original_finetuning, reconstruction_time):
        self.prepare()
        if self.parameters.get("schedule", "replace_steps") != "replace_steps":
            return self._run_additional_epochs(original_finetuning, reconstruction_time)
        return self._run_replacement(original_finetuning, reconstruction_time)

    def _finish(self):
        if self.steps != self.total_steps:
            raise RuntimeError("Observation replay did not match its declared fine-tuning budget.")
        self.diagnostics["total_finetune_budget"] = self.total_steps
        self.diagnostics["actual_finetune_steps"] = self.steps
        self.diagnostics["used_ids"] = [o["audit"]["image_id"] for o in self.observations if o["audit"]["training_steps"]]
        print(f"Observation replay completed: candidates={len(self.diagnostics['candidate_ids'])}; "
              f"accepted={len(self.observations)}; used={len(self.diagnostics['used_ids'])}; "
              f"steps={self.diagnostics['observation_steps']}/{self.steps}", flush=True)

    def _run_replacement(self, original_finetuning, reconstruction_time):
        scene = self.task.scene_model
        original_step = scene.optimization_step

        def step(keyframe_id=None, finetuning=False):
            if not finetuning:
                return original_step(keyframe_id, finetuning)
            index = (replay_slot(self.steps, self.total_steps, self.parameters["fraction"], len(self.observations))
                     if self.parameters["enabled"] else None)
            if index is None:
                result = original_step(keyframe_id, finetuning)
                self.diagnostics["original_steps"] += 1
            else:
                result = self.observation_step(self.observations[index])
                self.diagnostics["observation_steps"] += 1
            self.steps += 1
            return result

        scene.optimization_step = step
        try:
            result = original_finetuning(reconstruction_time + self.diagnostics["localization_seconds"])
        finally:
            scene.optimization_step = original_step
        self._finish()
        return result

    def _run_additional_epochs(self, original_finetuning, reconstruction_time):
        """Retain native epochs and append M draws at each scheduled boundary."""
        import torch
        scene = self.task.scene_model
        original_step, original_epoch = scene.optimization_step, scene.finetune_epoch
        native_rng = scene.gs_rng
        native_budget = self.total_steps
        epochs = max(self.task.args.save_at_finetune_epoch, default=0)
        count = len(self.observations) if self.parameters["enabled"] else 0
        scheduled = [e for e in range(1, epochs + 1) if count and extra_epoch_due(e, self.parameters["fraction"])]
        self.total_steps = native_budget + len(scheduled) * count
        matched_control = self.parameters["schedule"] == "keyframe_control"
        sample_seed = self._seed_for("additional-epoch-image-sampling-v1")
        extra_seed = self._seed_for("additional-epoch-gaussian-rng-v1")
        sampler = torch.Generator(device="cpu").manual_seed(sample_seed)
        extra_rng = torch.Generator(device=native_rng.device).manual_seed(extra_seed)
        self.diagnostics.update(schedule=self.parameters["schedule"], native_finetune_budget=native_budget,
            total_finetune_budget=self.total_steps, scheduled_extra_epochs=scheduled, extra_epochs=[],
            sampling="uniform-with-replacement", image_sampling_seed=sample_seed, extra_gaussian_seed=extra_seed,
            native_steps=0, extra_keyframe_steps=0, native_keyframe_sample_indices=[],
            keyframe_weights_before=scene.training_proba.detach().cpu().tolist(),
            native_rng_before_sha256=hashlib.sha256(native_rng.get_state().cpu().numpy().tobytes()).hexdigest())
        epoch_number = 0

        def native_step(keyframe_id=None, finetuning=False):
            result = original_step(keyframe_id, finetuning)
            if finetuning:
                self.steps += 1
                self.diagnostics["original_steps"] += 1
                self.diagnostics["native_steps"] += 1
                self.diagnostics["native_keyframe_sample_indices"].append(scene.last_trained_id)
            return result

        def epoch():
            nonlocal epoch_number
            result = original_epoch()
            epoch_number += 1
            if epoch_number not in scheduled:
                return result
            # Use independent streams so additions do not change native KF draws
            # or native background samples. Never reset an optimizer between epochs.
            indices = torch.randint(count, (count,), generator=sampler).tolist()
            drawn_keyframes = []
            scene.gs_rng = extra_rng
            try:
                for index in indices:
                    if matched_control:
                        original_step(finetuning=True)
                        drawn_keyframes.append(scene.last_trained_id)
                        self.diagnostics["original_steps"] += 1
                        self.diagnostics["extra_keyframe_steps"] += 1
                    else:
                        self.observation_step(self.observations[index])
                        self.diagnostics["observation_steps"] += 1
                    self.steps += 1
            finally:
                scene.gs_rng = native_rng
            self.diagnostics["extra_epochs"].append({"after_native_epoch": epoch_number, "draw_count": count,
                "observation_sample_indices": [] if matched_control else indices,
                "keyframe_sample_indices": drawn_keyframes})
            print(f"Additional fine-tuning epoch after native epoch {epoch_number}: "
                  f"draws={count}; source={'keyframes' if matched_control else 'observations'}", flush=True)
            return result

        scene.optimization_step, scene.finetune_epoch = native_step, epoch
        try:
            result = original_finetuning(reconstruction_time + self.diagnostics["localization_seconds"])
        finally:
            scene.optimization_step, scene.finetune_epoch, scene.gs_rng = original_step, original_epoch, native_rng
        if epoch_number != epochs or self.diagnostics["native_steps"] != native_budget:
            raise RuntimeError("Additional observation epochs changed the native epoch budget.")
        self.diagnostics["native_rng_after_sha256"] = hashlib.sha256(native_rng.get_state().cpu().numpy().tobytes()).hexdigest()
        self._finish()
        return result
