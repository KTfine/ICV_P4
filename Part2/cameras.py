"""Verify course camera conventions on training RGBs; export evaluation-only cameras."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np

from dataset import SCENES, read_split
from storage import write_json
from dataset import default_transform, prepare_rgb, raw_calibration
import os
CACHE = Path(os.environ.get("CV_PROJECT_CACHE", Path.home() / ".cache" / "cv-project4"))
from dataset import file_hash, reference_audit_partition

PART2 = Path(__file__).resolve().parent
CONVENTIONS = ("c2w_opencv", "w2c_opencv", "c2w_opengl", "w2c_opengl")
WAYMO_CORRECTION_ID = "waymo-fixed-metadata-extrinsic-v1"


def waymo_camera_delta(rgb_dir, image_ids):
    """Compose supplied calibration only; never fit a transform to model poses."""
    shared = None
    for image_id in image_ids:
        text = (Path(rgb_dir).parent / "calib" / f"{image_id}.txt").read_text()
        matches = re.findall(r"^\s*Tr_velo_to_cam\s*:\s*([^\r\n]+)", text, re.MULTILINE)
        if len(matches) != 1:
            raise ValueError("Expected one Tr_velo_to_cam calibration field.")
        values = np.asarray([float(value) for value in matches[0].split()])
        if values.shape != (12,):
            raise ValueError("Tr_velo_to_cam must contain 12 finite numbers.")
        matrix = np.eye(4)
        matrix[:3] = values.reshape(3, 4)
        validate_pose(matrix)
        if shared is not None and not np.array_equal(matrix, shared):
            raise ValueError("Waymo camera extrinsics changed across frames.")
        shared = matrix
    if shared is None:
        raise ValueError("No Waymo calibrations supplied.")
    axes = np.eye(4)
    axes[:3, :3] = [[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]]
    delta = axes @ np.linalg.inv(shared) @ np.linalg.inv(axes)
    validate_pose(delta)
    return delta


def validate_reference_correction(value, rgb_dir):
    """Verify declared corrected poses against immutable source files exactly once."""
    correction = value.get("reference_correction")
    if correction is None:
        return
    if (not isinstance(correction, dict)
            or value.get("dataset") != "waymo-405841" or value.get("reference_kind") != "proxy"
            or value.get("source_convention") != "c2w_opencv"
            or correction.get("id") != WAYMO_CORRECTION_ID
            or correction.get("applications") != 1 or correction.get("fitted_parameters") is not False):
        raise ValueError("Unsupported reference correction or invalid correction provenance.")
    ids = [frame["image_id"] for frame in value["frames"]]
    delta = waymo_camera_delta(rgb_dir, ids)
    recorded_delta = np.asarray(correction.get("delta"), dtype=float)
    if recorded_delta.shape != (4, 4) or not np.allclose(recorded_delta, delta, atol=1e-12, rtol=0):
        raise ValueError("Recorded Waymo correction differs from supplied calibration.")
    for frame in value["frames"]:
        raw = np.loadtxt(Path(rgb_dir).parent / "gt" / f"{frame['image_id']}.txt")
        expected = raw @ delta
        if not np.allclose(frame["c2w"], expected, atol=1e-10, rtol=0):
            raise ValueError("Corrected reference is inconsistent or was transformed more than once.")
    audit = correction.get("verification", {})
    residual = audit.get("median_sampson_pixels", float("inf"))
    support = audit.get("median_geometric_support", 0)
    if (not np.isfinite(residual) or not np.isfinite(support)
            or residual < 0 or residual >= 1.5 or not 0.65 <= support <= 1):
        raise ValueError("Corrected reference lacks the required training-only geometry audit.")


def source_cameras(dataset, rgb_dir, image_ids):
    """Parse source numbers without assuming that their transform is C2W."""
    from scipy.spatial.transform import Rotation
    poses, hashes = {}, {}
    if dataset == "waymo-405841":
        for image_id in image_ids:
            path = rgb_dir.parent / "gt" / f"{image_id}.txt"
            poses[image_id] = np.loadtxt(path)
            hashes[str(path.relative_to(rgb_dir.parent))] = file_hash(path)
    else:
        path = rgb_dir.parent / "cameras.json"
        hashes[path.name] = file_hash(path)
        for camera in json.loads(path.read_text()):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_quat(camera["cam_quat"]).as_matrix()
            pose[:3, 3] = camera["cam_trans"]
            poses[Path(camera["image_name"]).stem] = pose
    for pose in poses.values():
        validate_pose(pose)
    if set(poses) != set(image_ids):
        raise ValueError("Camera/image inventory mismatch.")
    return poses, hashes


def convert_pose(pose, convention):
    if convention not in CONVENTIONS:
        raise ValueError("Unknown source convention.")
    c2w = np.linalg.inv(pose) if convention.startswith("w2c") else pose.copy()
    if convention.endswith("opengl"):
        c2w = c2w @ np.diag([1., -1., -1., 1.])
    return c2w


def prepared_intrinsics(dataset, rgb_dir, image_id):
    k, _, source_size = raw_calibration(dataset, rgb_dir, image_id)
    transform = default_transform(dataset, rgb_dir, image_id)
    sx, sy = np.asarray(transform["resize"]) / source_size
    affine = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.]])
    return affine @ k


def matched_training_pairs(dataset, rgb_dir, train_ids):
    """Use deterministic training-only SIFT matches, not model predictions or test RGBs."""
    import cv2
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    sift = cv2.SIFT_create(nfeatures=4096)
    matcher = cv2.BFMatcher()
    features = {}

    def feature(image_id):
        if image_id not in features:
            image, _ = prepare_rgb(dataset, rgb_dir, image_id)
            gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
            keypoints, descriptors = sift.detectAndCompute(gray, None)
            features[image_id] = (np.array([keypoint.pt for keypoint in keypoints]), descriptors)
        return features[image_id]

    pairs = []
    pair_indices = [(index, gap) for gap in (6, 20)
                    for index in np.linspace(0, len(train_ids) - gap - 1, 12, dtype=int)]
    for index, gap in pair_indices:
        first, second = train_ids[index], train_ids[index + gap]
        points_a, desc_a = feature(first)
        points_b, desc_b = feature(second)
        if desc_a is None or desc_b is None:
            continue
        forward = {m.queryIdx: m.trainIdx for items in matcher.knnMatch(desc_a, desc_b, k=2)
                   if len(items) == 2 for m, n in [items] if m.distance < 0.75 * n.distance}
        reverse = {m.queryIdx: m.trainIdx for items in matcher.knnMatch(desc_b, desc_a, k=2)
                   if len(items) == 2 for m, n in [items] if m.distance < 0.75 * n.distance}
        selected = [(a, b) for a, b in forward.items() if reverse.get(b) == a]
        if len(selected) < 30:
            continue
        a = np.asarray([points_a[i] for i, _ in selected])
        b = np.asarray([points_b[j] for _, j in selected])
        _, mask = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 1.5, 0.999)
        if mask is None or int(mask.sum()) < 30:
            continue
        keep = mask.ravel().astype(bool)
        pairs.append((first, second, a[keep], b[keep]))
    if len(pairs) < 6:
        raise ValueError("Insufficient independent training pairs to verify the camera convention.")
    return pairs


def check_convention(poses, intrinsics, pairs, convention):
    import cv2
    results = []
    for first, second, a, b in pairs:
        relative = np.linalg.inv(convert_pose(poses[second], convention)) @ convert_pose(poses[first], convention)
        r, t = relative[:3, :3], relative[:3, 3]
        if np.linalg.norm(t) < 1e-8:
            continue
        skew = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        ka, kb = intrinsics[first], intrinsics[second]
        f = np.linalg.inv(kb).T @ skew @ r @ np.linalg.inv(ka)
        ah, bh = np.column_stack([a, np.ones(len(a))]), np.column_stack([b, np.ones(len(b))])
        fa, ftb = ah @ f.T, bh @ f
        distance = np.abs((bh * fa).sum(1)) / np.sqrt((fa[:, :2]**2).sum(1) + (ftb[:, :2]**2).sum(1) + 1e-20)
        points_h = cv2.triangulatePoints(ka @ np.eye(4)[:3], kb @ relative[:3], a.T, b.T)
        valid = np.abs(points_h[3]) > 1e-12
        xyz = points_h[:3, valid] / points_h[3, valid]
        positive = np.zeros(len(a), dtype=bool)
        positive[valid] = (xyz[2] > 0) & ((r @ xyz + t[:, None])[2] > 0)
        joint = (distance < 2.0) & positive
        results.append({"first": first, "second": second, "matches": len(a),
                        "median_sampson_pixels": float(np.median(distance)),
                        "positive_depth_fraction": float(positive.mean()),
                        "geometric_support_fraction": float(joint.mean())})
    return {"pairs": results,
            "median_sampson_pixels": float(np.median([p["median_sampson_pixels"] for p in results])),
            "median_geometric_support": float(np.median([p["geometric_support_fraction"] for p in results]))}


def prepare_dataset(dataset, split, destination, *, audit_only=False, waymo_correction="none"):
    rgb_dir = SCENES[dataset]
    ids = [path.stem for path in sorted(rgb_dir.glob("*.png"))]
    poses, source_hashes = source_cameras(dataset, rgb_dir, ids)
    intrinsics = {image_id: prepared_intrinsics(dataset, rgb_dir, image_id) for image_id in ids}
    pairs = matched_training_pairs(dataset, rgb_dir, split["full_train_ids"])
    audit = {name: check_convention(poses, intrinsics, pairs, name) for name in CONVENTIONS}
    ranked = sorted(audit, key=lambda name: audit[name]["median_geometric_support"], reverse=True)
    best, runner_up = ranked[:2]
    support_margin = audit[best]["median_geometric_support"] - audit[runner_up]["median_geometric_support"]
    other_residual = min(audit[name]["median_sampson_pixels"] for name in ranked[1:])
    residual_margin = (other_residual > 4 * audit[best]["median_sampson_pixels"]
                       and other_residual - audit[best]["median_sampson_pixels"] > 0.4)
    verified = (audit[best]["median_geometric_support"] >= 0.65
                and audit[best]["median_sampson_pixels"] < 1.5
                and (support_margin > 0.15 or residual_margin))
    correction = None
    if waymo_correction not in ("none", "fixed-extrinsic"):
        raise ValueError("Unknown Waymo reference correction.")
    if dataset == "waymo-405841" and waymo_correction == "fixed-extrinsic":
        if not verified or best != "c2w_opencv":
            raise ValueError("Fixed Waymo composition requires the verified raw OpenCV C2W convention.")
        delta = waymo_camera_delta(rgb_dir, ids)
        poses = {image_id: pose @ delta for image_id, pose in poses.items()}
        corrected_audit = check_convention(poses, intrinsics, pairs, "c2w_opencv")
        verified = (corrected_audit["median_sampson_pixels"] < 1.5
                    and corrected_audit["median_geometric_support"] >= 0.65)
        correction = {
            "id": WAYMO_CORRECTION_ID, "applications": 1, "fitted_parameters": False,
            "formula": "T_camera = T_course @ Q4 @ inverse(Tr_velo_to_cam4) @ inverse(Q4)",
            "delta": delta.tolist(), "verification": corrected_audit,
            "conditional_semantics": "Course pose interpreted as vehicle-origin pose in OpenCV-aligned axes; source exporter unavailable.",
            "limitations": "Training geometry supports this metadata-only interpretation, not independently certified sensor accuracy or scale.",
        }
    print(json.dumps({"dataset": dataset, "selected_convention": best, "verified": verified,
                      "reference_correction": correction,
                      "candidates": {name: {key: value for key, value in score.items() if key != "pairs"}
                                     for name, score in audit.items()}}, indent=2), flush=True)
    if audit_only:
        return verified
    if not verified:
        raise ValueError(f"Camera convention was not unambiguously verified for {dataset}; no manifest exported.")
    transform = default_transform(dataset, rgb_dir, ids[0])
    frames = []
    for image_id in ids:
        if default_transform(dataset, rgb_dir, image_id) != transform:
            raise ValueError("Mixed image sizes need a per-frame preprocessing protocol.")
        frames.append({"image_id": image_id, "c2w": convert_pose(poses[image_id], best).tolist(),
                       "K": intrinsics[image_id].tolist(), "width": transform["resize"][0], "height": transform["resize"][1]})
    calibration_files = sorted((rgb_dir.parent / "calib").glob("*.txt")) if dataset == "waymo-405841" else [rgb_dir.parent / "intrinsics.json"]
    source_hashes.update({str(path.relative_to(rgb_dir.parent)): file_hash(path) for path in calibration_files})
    value = {"dataset": dataset, "camera_convention": "opencv_c2w", "pose_convention_verified": True,
             "reference_kind": "proxy", "units": "source coordinate units (metric scale not independently verified)",
             "source": "Course Project4.zip camera metadata; convention verified geometrically on frozen training RGBs only.",
             "source_convention": best, "source_sha256": source_hashes,
             "verification": {"method": "training-only-sift-sampson-cheirality-v2", "seed": 42,
                              "full_train_ids": split["full_train_ids"],
                              "partition_sha256": reference_audit_partition(split, dataset),
                              "candidates": audit,
                              "note": "Convention validation is not a guarantee of reference pose accuracy; source poses are unchanged."},
             "reference_transform": transform, "frames": frames}
    if correction is not None:
        value["reference_correction"] = correction
        value["source"] = "Course Project4.zip cameras with fixed Waymo calibration composition; training-RGB verified conditional proxy."
        value["verification"]["note"] = "Candidates audit the unmodified source convention; reference_correction audits the composed cameras. Raw source files remain unchanged."
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{dataset}.json"
    write_json(path, value)
    load_references(path, dataset, split["full_train_ids"] + split["val_ids"] + split["test_ids"], split=split)
    return True


def main():
    from dataset import DEFAULT_SPARSE_SELECTION, FULL_SELECTIONS, SPARSE_SELECTION_PROTOCOLS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CACHE / "references-v2")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--sparse-selection", choices=SPARSE_SELECTION_PROTOCOLS, default=DEFAULT_SPARSE_SELECTION)
    parser.add_argument("--full-selection", choices=FULL_SELECTIONS, default="all")
    parser.add_argument("--waymo-correction", choices=("none", "fixed-extrinsic"), default="none",
                        help="Explicit metadata-only Waymo correction; use a new output directory.")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(PART2):
        parser.error("Store camera manifests outside the public Part2 report tree.")
    verified = []
    for dataset in SCENES:
        split = read_split(PART2 / "splits" / f"{dataset}.json", dataset,
                                  sparse_selection=args.sparse_selection, full_selection=args.full_selection)
        verified.append(prepare_dataset(dataset, split, args.output, audit_only=args.audit_only,
                                        waymo_correction=args.waymo_correction))
    return 0 if all(verified) else 1



def load_references(path, dataset, required_ids, *, split):
    import numpy as np
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("dataset") != dataset or value.get("camera_convention") != "opencv_c2w":
        raise ValueError("Reference cameras must declare the dataset and OpenCV C2W convention.")
    if value.get("pose_convention_verified") is not True:
        raise ValueError("Unverified camera conventions cannot produce trustworthy pose/rendering scores.")
    verification = value.get("verification", {})
    if (verification.get("full_train_ids") != split["full_train_ids"]
            or verification.get("partition_sha256") != reference_audit_partition(split, dataset)
            or verification.get("seed") != 42):
        raise ValueError("Reference convention audit belongs to an old split; regenerate it on the current Full training set.")
    if value.get("reference_kind") not in {"proxy", "ground_truth"} or not value.get("units") or not value.get("source"):
        raise ValueError("Reference cameras must declare their source, kind and coordinate units.")
    if "source_sha256" in value:
        from dataset import SCENES
        source_root = SCENES[dataset].parent.resolve()
        for relative, expected in value["source_sha256"].items():
            source = (source_root / relative).resolve()
            if not source.is_relative_to(source_root) or file_hash(source) != expected:
                raise ValueError("Reference source calibration/poses changed after geometry verification.")
    transform = value.get("reference_transform")
    if not isinstance(transform, dict) or set(transform) != {"undistort", "resize", "crop", "resample"}:
        raise ValueError("Reference cameras require an explicit, complete reference_transform.")
    frames = value.get("frames")
    if not isinstance(frames, list):
        raise ValueError("Reference cameras must contain a frames list.")
    result = {}
    for frame in frames:
        image_id = frame.get("image_id")
        if not isinstance(image_id, str) or image_id in result:
            raise ValueError("Reference camera IDs must be unique strings.")
        c2w = np.asarray(frame.get("c2w"), dtype=float)
        k = np.asarray(frame.get("K"), dtype=float)
        validate_pose(c2w)
        if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError(f"Invalid reference intrinsics: {image_id}")
        if not np.allclose(k[2], [0, 0, 1]) or abs(k[0, 1]) > 1e-8 or abs(k[1, 0]) > 1e-8:
            raise ValueError("Only zero-skew pinhole evaluation cameras are supported.")
        if any(type(frame.get(key)) is not int or frame[key] <= 0 for key in ("width", "height")):
            raise ValueError("Reference cameras need positive integer image dimensions.")
        result[image_id] = {**frame, "c2w": c2w, "K": k}
    if not set(required_ids) <= result.keys():
        raise ValueError("Reference cameras must cover every required training and selected held-out image.")
    if "reference_correction" in value:
        from dataset import SCENES
        validate_reference_correction(value, SCENES[dataset])
    return value, result


def validate_pose(pose):
    import numpy as np
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]):
        raise ValueError("Camera poses must be finite 4x4 rigid transforms.")
    rotation = pose[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-4) or not np.isclose(np.linalg.det(rotation), 1, atol=2e-4):
        raise ValueError("Camera pose rotation is not proper and orthonormal.")


def align_training_trajectory(estimated, references, ordered_ids):
    import numpy as np
    ids = [image_id for image_id in ordered_ids if image_id in estimated]
    if len(ids) < 3 or set(estimated) - set(ordered_ids):
        raise ValueError("Alignment requires at least three registered training poses and no held-out poses.")
    poses = np.asarray([estimated[image_id] for image_id in ids], dtype=float)
    target = np.asarray([references[image_id]["c2w"] for image_id in ids])
    for pose in poses:
        validate_pose(pose)
    x, y = poses[:, :3, 3], target[:, :3, 3]
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - xm, y - ym
    for centered in (xc, yc):
        singular = np.linalg.svd(centered, compute_uv=False)
        if singular[0] < 1e-12 or singular[1] <= singular[0] * 1e-8:
            raise ValueError("Coincident or collinear camera centers make global Sim(3) alignment ambiguous.")
    u, singular, vt = np.linalg.svd(yc.T @ xc / len(ids))
    if singular[1] <= singular[0] * 1e-8:
        raise ValueError("Degenerate cross-covariance prevents global alignment.")
    signs = np.array([1., 1., np.linalg.det(u @ vt)])
    rotation = u @ np.diag(signs) @ vt
    scale = float(singular @ signs / (xc * xc).sum() * len(ids))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Sim(3) alignment needs a positive finite scale.")
    translation = ym - scale * rotation @ xm
    centers = scale * x @ rotation.T + translation
    aligned_rotations = rotation @ poses[:, :3, :3]
    relative = np.swapaxes(target[:, :3, :3], 1, 2) @ aligned_rotations
    angles = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return {"scale": scale, "rotation": rotation, "translation": translation,
            "ate_rmse": float(np.sqrt(np.mean(np.sum((centers - y)**2, axis=1)))),
            "rotation_error_deg": float(angles.mean()), "registered_ids": ids}


def camera_in_model_coordinates(reference_c2w, alignment):
    import numpy as np
    pose = np.eye(4)
    r, s, t = alignment["rotation"], alignment["scale"], alignment["translation"]
    pose[:3, :3] = r.T @ reference_c2w[:3, :3]
    pose[:3, 3] = r.T @ (reference_c2w[:3, 3] - t) / s
    return np.linalg.inv(pose)


def projection_matrix(intrinsics, width, height, device="cuda"):
    """OpenCV pixel-center pinhole projection, shared by all three renderers."""
    import torch
    k = torch.as_tensor(intrinsics, dtype=torch.float32, device=device)
    near, far = 0.01, 10000.0
    matrix = torch.zeros((4, 4), device=device)
    matrix[0, 0], matrix[1, 1] = 2 * k[0, 0] / width, 2 * k[1, 1] / height
    matrix[0, 2] = (2 * k[0, 2] + 1) / width - 1
    matrix[1, 2] = (2 * k[1, 2] + 1) / height - 1
    matrix[2, 2], matrix[2, 3], matrix[3, 2] = far / (far - near), -far * near / (far - near), 1
    return matrix.T.contiguous()
