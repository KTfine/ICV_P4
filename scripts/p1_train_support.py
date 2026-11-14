"""Shared explicit-split adapters for the official 3DGS implementation.

Geometry helpers import no torch and can be tested without a GPU. Predicted
cameras and points always stay in their estimated coordinate system. Reference
poses are used only for a train-fitted global evaluation alignment. The explicit
camera-depth diagnostic additionally uses training reference K before step zero.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT_ROOT = Path(os.environ.get('P4_ENV', sys.prefix)).resolve()


def project_path(path, label="resource", *, must_exist=True, root=PROJECT_ROOT):
    """Reject external paths before opening files, including escaping symlinks.

An explicit root is accepted for isolated CPU fixtures. Production callers use
the fixed new-project root. Multi-link regular files are rejected because their
content could otherwise remain shared with an old project.
"""
    root = Path(os.path.abspath(root))
    candidate = Path(os.path.abspath(path))
    if not candidate.is_relative_to(root):
        raise ValueError(f"{label} must stay in the new project: {candidate}")
    resolved_root = root.resolve(strict=True)
    if resolved_root != root:
        raise ValueError(f"Project root must not redirect through a symlink: {root}")
    resolved = candidate.resolve(strict=must_exist)
    if not resolved.is_relative_to(resolved_root):
        raise ValueError(f"{label} symlink escapes the new project: {candidate}")
    if resolved.is_file() and resolved.stat().st_nlink > 1:
        raise ValueError(f"{label} must be an independent file, not a hard link: {candidate}")
    return resolved


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_single_gpu_environment():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]+", visible):
        raise RuntimeError("Launch through scripts/run_gpu.sh: exactly one guarded GPU UUID is required")
    if Path(sys.prefix).resolve() != ENVIRONMENT_ROOT:
        raise RuntimeError(f"Wrong environment: {sys.prefix}")
    if Path(os.environ.get("P4_ROOT", "")).resolve() != PROJECT_ROOT:
        raise RuntimeError("Source the new project's scripts/activate.sh first")
    for name in ("TORCH_HOME", "HF_HOME", "XDG_CACHE_HOME", "TORCH_EXTENSIONS_DIR"):
        if name in os.environ:
            project_path(os.environ[name], name, must_exist=False)


def nearest_rotation(matrix):
    u, _, vt = np.linalg.svd(matrix)
    sign = np.linalg.det(u @ vt)
    return u @ np.diag([1.0, 1.0, sign]) @ vt


def fit_similarity(predicted_c2w, reference_c2w):
    """Fit ref_point = scale * rotation @ pred_point + translation.

Full/planar trajectories use center-only Umeyama. Near-collinear camera
centers leave rotation around the travel direction unobservable: use the mean
relative camera orientation to determine one global rotation in that case.
No held-out cameras are fitted, and no per-frame corrections are made.
"""
    pred = np.asarray(predicted_c2w, dtype=np.float64)
    ref = np.asarray(reference_c2w, dtype=np.float64)
    if pred.shape != ref.shape or pred.ndim != 3 or pred.shape[1:] != (4, 4) or len(pred) < 3:
        raise ValueError("Alignment requires at least three corresponding 4x4 camera poses")
    if not np.isfinite(pred).all() or not np.isfinite(ref).all():
        raise ValueError("Non-finite camera pose")
    x, y = pred[:, :3, 3], ref[:, :3, 3]
    xmean, ymean = x.mean(0), y.mean(0)
    xc, yc = x - xmean, y - ymean
    singular = np.linalg.svd(xc, compute_uv=False)
    if singular[0] < 1e-10 or np.linalg.norm(yc) < 1e-10:
        raise ValueError("Stationary camera centers cannot determine monocular scale")
    ratio = float(singular[1] / singular[0])
    reference_singular = np.linalg.svd(yc, compute_uv=False)
    reference_ratio = float(reference_singular[1] / reference_singular[0])
    # Choose the protocol from the shared reference trajectory, so differently
    # noisy estimates cannot switch to different alignment rules for one scene.
    if reference_ratio < 1e-3:
        relative = ref[:, :3, :3] @ np.transpose(pred[:, :3, :3], (0, 2, 1))
        rotation = nearest_rotation(relative.sum(0))
        method = "orientation_constrained_collinear_similarity"
    else:
        rotation = nearest_rotation(yc.T @ xc)
        method = "center_umeyama_similarity"
    rotated = xc @ rotation.T
    scale = float(np.sum(yc * rotated) / np.sum(xc * xc))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid/non-positive alignment scale; check pose conventions")
    translation = ymean - scale * rotation @ xmean
    fitted = scale * (x @ rotation.T) + translation
    errors = np.linalg.norm(fitted - y, axis=1)
    aligned_rotations = rotation[None] @ pred[:, :3, :3]
    residual = np.transpose(ref[:, :3, :3], (0, 2, 1)) @ aligned_rotations
    cosines = np.clip((np.trace(residual, axis1=1, axis2=2) - 1) / 2, -1, 1)
    rotation_errors = np.degrees(np.arccos(cosines))
    ref_radius = float(np.sqrt(np.mean(np.sum(yc * yc, axis=1))))
    return {
        "scale": scale, "rotation": rotation.tolist(), "translation": translation.tolist(),
        "method": method, "trajectory_second_to_first_singular_ratio": ratio,
        "reference_trajectory_second_to_first_singular_ratio": reference_ratio,
        "fit_camera_count": len(pred), "ate_rmse_reference_units": float(np.sqrt(np.mean(errors ** 2))),
        "ate_rmse_over_reference_rms_radius": float(np.sqrt(np.mean(errors ** 2)) / ref_radius),
        "rotation_mean_deg": float(np.mean(rotation_errors)),
        "rotation_median_deg": float(np.median(rotation_errors)),
        "translation_error_per_camera": errors.tolist(), "rotation_error_deg_per_camera": rotation_errors.tolist(),
        "note": "One global train-only alignment. Reference coordinate units are not assumed to be meters.",
    }


def reference_camera_in_prediction(c2w, alignment):
    c2w = np.asarray(c2w, dtype=np.float64)
    rotation = np.asarray(alignment["rotation"], dtype=np.float64)
    translation = np.asarray(alignment["translation"], dtype=np.float64)
    result = np.eye(4)
    result[:3, :3] = rotation.T @ c2w[:3, :3]
    result[:3, 3] = rotation.T @ (c2w[:3, 3] - translation) / alignment["scale"]
    return result


def projection_from_intrinsics(K, width, height, znear=0.01, zfar=100.0):
    """Column-vector OpenCV projection for rasterizer's ndc2Pix convention.

The CUDA rasterizer maps NDC x to ((x+1)*W-1)/2. The +1 below preserves
OpenCV's integer pixel centers and avoids an unintentional half-pixel shift.
"""
    K = np.asarray(K, dtype=np.float64)
    if K.shape != (3, 3) or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("Invalid camera intrinsics")
    if abs(K[0, 1]) > 1e-8 or abs(K[1, 0]) > 1e-8:
        raise ValueError("Skewed intrinsics are unsupported by the stock covariance rasterizer")
    matrix = np.zeros((4, 4), dtype=np.float32)
    matrix[0, 0] = 2 * K[0, 0] / width
    matrix[1, 1] = 2 * K[1, 1] / height
    matrix[0, 2] = (2 * K[0, 2] + 1 - width) / width
    matrix[1, 2] = (2 * K[1, 2] + 1 - height) / height
    matrix[2, 2] = zfar / (zfar - znear)
    matrix[2, 3] = -zfar * znear / (zfar - znear)
    matrix[3, 2] = 1
    return matrix


def validate_split_content(frames, *, project_root=PROJECT_ROOT, split_protocol=None):
    """Fail closed on missing hashes, changed files, or cross-split RGB reuse.

All RGB is decoded here only for deterministic integrity checks, including
held-out RGB. It is never passed to reconstruction or optimization by this
function. Legacy manifests require byte hashes; supplied pixel hashes are also
verified. Actual RGB hashes catch equal pixels with different file encodings.
"""
    from p1_split import assign_splits, image_integrity, validate_split_isolation

    declared = {"image_sha256": {}, "image_pixel_sha256": {}}
    actual_pixels = {}
    actual_frames = []
    fixed_holdout = isinstance(split_protocol, dict) and split_protocol.get("policy") == "fixed-holdout"
    if any(f.get("split") == "excluded" for f in frames) and not fixed_holdout:
        raise ValueError("Excluded frames require the frozen fixed-holdout split protocol")

    def remember(groups, digest, frame, field):
        previous = groups.get(digest)
        if previous is not None and previous["split"] != frame["split"]:
            raise ValueError(
                f"Content leakage across splits ({field}): "
                f"{previous['name']} [{previous['split']}] and "
                f"{frame['name']} [{frame['split']}]"
            )
        groups[digest] = frame

    for frame in frames:
        if frame.get("split") not in {"train", "val", "test", "excluded"}:
            raise ValueError(f"Unknown split for frame {frame['name']}: {frame.get('split')}")
        for field, groups in declared.items():
            if field not in frame:
                if field == "image_sha256":
                    raise ValueError(f"Missing required image_sha256 for frame {frame['name']}")
                continue
            digest = frame[field]
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                raise ValueError(f"Invalid {field} for frame {frame['name']}")
            if frame["split"] != "excluded":
                remember(groups, digest.lower(), frame, field)

    for frame in frames:
        image_path = project_path(frame["image_path"], f"image {frame['name']}", root=project_root)
        frame["image_path"] = str(image_path)
        integrity = image_integrity(image_path)
        for field in declared:
            if field in frame and integrity[field] != frame[field].lower():
                raise ValueError(f"Processed image changed after preparation ({field}): {frame['name']}")
        if frame["split"] != "excluded":
            remember(actual_pixels, integrity["image_pixel_sha256"], frame, "decoded RGB")
        actual_frames.append({**frame, **integrity})

    audited_rule = fixed_holdout or (isinstance(split_protocol, dict)
                                    and split_protocol.get("policy") == "llff-holdout")
    if audited_rule:
        # Recompute the published rule from actual pixels, not exclusion flags.
        # This also rejects missing/reordered original ranks and protected sparse
        # conflicts; held-out IDs cannot be shifted to make a run look valid.
        validate_split_isolation(actual_frames)
        expected, _ = assign_splits(actual_frames, split_protocol)
        fields = ("split", "nominal_split", "sparse_input", "exclusion_reason", "duplicate_of_heldout_names")
        for actual, rebuilt in zip(actual_frames, expected):
            for field in fields:
                if actual.get(field) != rebuilt.get(field):
                    raise ValueError(f"Frame disagrees with frozen {split_protocol['policy']} rule ({field}): {actual['name']}")


def initialization_context(initialization, manifest_path, *, project_root=PROJECT_ROOT):
    """Validate optional controls without changing the original baseline path."""
    initialization = project_path(initialization, "initialization", root=project_root)
    manifest_path = project_path(manifest_path, "manifest", root=project_root)
    sidecar = initialization / "training-context.json"
    if not sidecar.exists():
        return None
    sidecar = project_path(sidecar, "initialization context", root=project_root)
    context = json.loads(sidecar.read_text(encoding="utf-8"))
    kind = context.get("kind")
    if context.get("schema_version") != 1 or kind != "camera-depth-oracle":
        raise ValueError("Unsupported initialization context")
    if context.get("variant") not in {"pred-k-pred-pose", "ref-k-pred-pose"}:
        raise ValueError("Unsupported camera-depth diagnostic variant")

    def resolve(value, label):
        value = Path(value)
        return project_path(value if value.is_absolute() else Path(project_root) / value,
                            label, root=project_root)

    original = resolve(context["baseline_initialization"], "context baseline")
    model = resolve(context["baseline_model"], "context baseline model")
    config = resolve(context.get("config_path", context.get("config", "")), "context config")
    checks = [(manifest_path, "manifest_sha256"), (config, "config_sha256"),
              (initialization / "cameras.json", "cameras_sha256"),
              (initialization / "points.ply", "points_sha256"),
              (original / "cameras.json", "baseline_cameras_sha256"),
              (original / "points.ply", "baseline_points_sha256")]
    for path, key in checks:
        path = project_path(path, key, root=project_root)
        if file_hash(path) != context.get(key):
            raise ValueError(f"Initialization context input changed: {key}")
    baseline_protocol = json.loads(project_path(model / "training_protocol.json", "baseline protocol",
                                               root=project_root).read_text())
    for field, source in (("manifest_sha256", "manifest_sha256"),
                          ("cameras_sha256", "baseline_cameras_sha256"),
                          ("points_sha256", "baseline_points_sha256")):
        if baseline_protocol[field] != context[source]:
            raise ValueError(f"Context does not match trained baseline: {field}")
    manifest = json.loads(manifest_path.read_text())
    names = [f["name"] for f in manifest["frames"] if f["split"] == "train"]
    original_cameras = json.loads((original / "cameras.json").read_text())["cameras"]
    if [c["name"] for c in original_cameras] != names:
        raise ValueError("Context baseline must cover all training cameras in order")
    if (context.get("cameras_extent_policy") != "normal" or
        context.get("evaluation_alignment_policy") != "normal_train_fit" or
        "fixed_cameras_extent" in context or "fixed_evaluation_alignment" in context):
        raise ValueError("Coherent initialization must use normal scale and evaluation alignment")
    expected_usage = {"training_K": context["variant"] == "ref-k-pred-pose",
                      "training_pose": False, "heldout_fit_or_optimization": False}
    if context.get("reference_usage") != expected_usage:
        raise ValueError("Diagnostic permits training reference K only; no reference pose inputs")
    result = dict(context)
    result.update(kind=kind, sidecar_sha256=file_hash(sidecar), sidecar_name=sidecar.name)
    return result


def read_protocol(manifest_path, initialization, *, project_root=PROJECT_ROOT):
    manifest_path = project_path(manifest_path, "manifest", root=project_root)
    initialization = project_path(initialization, "initialization", root=project_root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cameras_path = project_path(initialization / "cameras.json", "initialized cameras", root=project_root)
    initialization_data = json.loads(cameras_path.read_text(encoding="utf-8"))
    entries = initialization_data["cameras"]
    if isinstance(entries, dict):
        entries = [{"name": name, **value} for name, value in entries.items()]
    frames = manifest["frames"]
    frame_names = [f["name"] for f in frames]
    if len(set(frame_names)) != len(frames):
        raise ValueError("Duplicate scene frame names")
    predicted = {camera["name"]: camera for camera in entries}
    if len(predicted) != len(entries):
        raise ValueError("Duplicate initialized camera names")
    train_names = {f["name"] for f in frames if f["split"] == "train"}
    extra = set(predicted) - train_names
    if extra:
        raise ValueError(f"Initialization contains non-training cameras: {sorted(extra)}")
    validate_split_content(frames, project_root=project_root, split_protocol=manifest.get("split_protocol"))
    train_frames = [f for f in frames if f["split"] == "train" and f["name"] in predicted]
    alignment = fit_similarity([predicted[f["name"]]["c2w"] for f in train_frames],
                               [f.get("c2w_ref", f["c2w"]) for f in train_frames])
    alignment["fit_names"] = [f["name"] for f in train_frames]
    alignment["reference_provenance"] = manifest.get("reference_provenance", "not specified")
    registration = {"requested_training_cameras": len(train_names), "registered_training_cameras": len(predicted),
                    "registration_rate": len(predicted) / len(train_names),
                    "missing_training_names": sorted(train_names - set(predicted))}
    context = initialization_context(initialization, manifest_path, project_root=project_root)
    if context is not None:
        registration["initialization_context_kind"] = context["kind"]
    return manifest, predicted, train_frames, alignment, registration


def build_camera(frame, K, c2w, uid):
    import torch
    from PIL import Image
    from scene.cameras import Camera
    K = np.asarray(K, dtype=np.float64)
    w, h = int(frame["width"]), int(frame["height"])
    w2c = np.linalg.inv(np.asarray(c2w, dtype=np.float64))
    image_path = project_path(frame["image_path"], f"image {frame['name']}")
    if frame.get("image_sha256") and file_hash(image_path) != frame["image_sha256"]:
        raise ValueError(f"Processed image changed after preparation: {frame['name']}")
    with Image.open(image_path) as source:
        if source.size != (w, h):
            raise ValueError(f"Image dimensions disagree with manifest for {frame['name']}")
        camera = Camera((w, h), uid, w2c[:3, :3].T, w2c[:3, 3],
                        2 * math.atan(w / (2 * K[0, 0])), 2 * math.atan(h / (2 * K[1, 1])),
                        None, source.convert("RGB"), None, frame["name"], uid, data_device="cpu",
                        train_test_exp=False, is_test_dataset=frame["split"] != "train", is_test_view=False)
    camera.alpha_mask = None
    projection = projection_from_intrinsics(K, w, h, camera.znear, camera.zfar)
    camera.projection_matrix = torch.tensor(projection, device="cuda").T.contiguous()
    camera.full_proj_transform = camera.world_view_transform @ camera.projection_matrix
    camera.K = K
    camera.c2w = np.asarray(c2w)
    return camera


def offline_lpips_vgg():
    """Load metric weights solely from the already migrated/verified new cache."""
    import torch
    import lpips
    manifest_path = project_path(PROJECT_ROOT / "configs/reusable-assets.json", "weight manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    matches = [item for item in manifest.get("assets", [])
               if item["file"] == "vgg16-397923af.pth" and item.get("verified")]
    if manifest.get("status") != "verified" or len(matches) != 1:
        raise ValueError("Run scripts/p1_setup_assets.py first")
    project_path(matches[0]["server_path"], "verified VGG16")
    cached = project_path(PROJECT_ROOT / "cache/torch/hub/checkpoints/vgg16-397923af.pth", "VGG16 cache")
    if file_hash(cached) != matches[0]["sha256"]:
        raise ValueError("Cached VGG16 hash differs from the pinned weight")
    torch.hub.set_dir(str(PROJECT_ROOT / "cache/torch/hub"))

    def refuse_download(*_args, **_kwargs):
        raise RuntimeError("Metric weights must already exist in the new project; network downloads disabled")

    torch.hub.download_url_to_file = refuse_download
    model = lpips.LPIPS(net="vgg", verbose=False).eval().cuda()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def make_scene_class(manifest_path, initialization, *, build_validation=True):
    """Create an upstream Scene-compatible adapter without changing upstream files."""
    initialization = project_path(initialization, "initialization")

    class ExplicitSplitScene:
        def __init__(self, args, gaussians, load_iteration=None, shuffle=True, resolution_scales=(1.0,)):
            import torch
            from scene.dataset_readers import fetchPly
            if tuple(resolution_scales) != (1.0,):
                raise ValueError("Part 1 uses exactly the manifest's native image resolution")
            self.model_path = str(project_path(args.model_path, "model output", must_exist=False))
            self.gaussians = gaussians
            self.loaded_iter = load_iteration
            self.manifest, predicted, train_frames, self.alignment, self.registration = read_protocol(manifest_path, initialization)
            self.train_cameras = [build_camera(f, predicted[f["name"]]["K"], predicted[f["name"]]["c2w"], i)
                                  for i, f in enumerate(train_frames)]
            self.test_cameras = []
            if build_validation:
                for f in self.manifest["frames"]:
                    if f["split"] == "val":
                        self.test_cameras.append(build_camera(f, f.get("K_ref", f["K"]),
                            reference_camera_in_prediction(f.get("c2w_ref", f["c2w"]), self.alignment), len(self.test_cameras)))
            centers = np.array([predicted[f["name"]]["c2w"] for f in train_frames])[:, :3, 3]
            self.cameras_extent = float(1.1 * np.max(np.linalg.norm(centers - centers.mean(0), axis=1)))
            if self.cameras_extent < 1e-8:
                raise ValueError("Degenerate estimated trajectory extent")
            if shuffle:
                random.shuffle(self.train_cameras)
            Path(self.model_path).mkdir(parents=True, exist_ok=True)
            write_json(Path(self.model_path) / "alignment.json", self.alignment)
            write_json(Path(self.model_path) / "registration.json", self.registration)
            if load_iteration is None:
                points_path = project_path(initialization / "points.ply", "initial points")
                shutil.copyfile(points_path, Path(self.model_path) / "input.ply")
                gaussians.create_from_pcd(fetchPly(str(points_path)), self.train_cameras, self.cameras_extent)
                # Exposure parameters exist in current upstream, but are not fitted/used.
                gaussians._exposure.requires_grad_(False)
            else:
                point_cloud_path = project_path(Path(self.model_path) / "point_cloud" / f"iteration_{load_iteration}" / "point_cloud.ply", "trained point cloud")
                gaussians.load_ply(str(point_cloud_path), False)
            self.started = time.perf_counter()
            torch.cuda.synchronize()

        def save(self, iteration):
            directory = Path(self.model_path) / "point_cloud" / f"iteration_{iteration}"
            directory.mkdir(parents=True, exist_ok=True)
            self.gaussians.save_ply(str(directory / "point_cloud.ply"))
            write_json(directory / "metadata.json", {"iteration": iteration, "active_sh_degree": self.gaussians.active_sh_degree,
                       "gaussian_count": int(len(self.gaussians.get_xyz)), "saved_at_unix": time.time()})

        def getTrainCameras(self, scale=1.0):
            if scale != 1.0:
                raise ValueError("Unexpected camera scale")
            return self.train_cameras

        def getTestCameras(self, scale=1.0):
            # Upstream calls these test cameras; they are exclusively VALIDATION.
            return self.test_cameras

    return ExplicitSplitScene
