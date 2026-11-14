#!/usr/bin/env python3
"""Import a PINHOLE Mip-NeRF 360 scene into the shared Part 1 manifest.

CPU only. Official COLMAP cameras are evaluation references; its points3D are
never read. Images are independent byte-preserving copies of the chosen official
image directory. All outputs stay inside the new project.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "4"

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct

import numpy as np
from PIL import Image

from p1_split import PIXEL_HASH_ALGORITHM, assign_splits, image_integrity, llff_split_protocol
from p1_train_support import PROJECT_ROOT, project_path, validate_split_content


def validate_camera(K, c2w):
    K, c2w = np.asarray(K), np.asarray(c2w)
    if K.shape != (3, 3) or c2w.shape != (4, 4) or not np.isfinite(K).all() or not np.isfinite(c2w).all():
        raise ValueError("Invalid/nonfinite pinhole camera")
    if min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K[2], [0, 0, 1]):
        raise ValueError("Invalid pinhole intrinsics")
    R = c2w[:3, :3]
    if (not np.allclose(R.T @ R, np.eye(3), atol=1e-8)
            or not np.isclose(np.linalg.det(R), 1., atol=1e-8)
            or not np.allclose(c2w[3], [0, 0, 0, 1])):
        raise ValueError("Invalid rigid camera transform")


def write_immutable_json(path, value):
    path = Path(path)
    data = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Immutable artifact changed; choose a fresh output: {path}")
        return
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(data)
    partial.replace(path)


def diagnose(manifest, output):
    # The optional scientific dependencies are already installed in the server's
    # validated environment. Binary import/integrity fixtures need only NumPy/PIL.
    from p1_prepare import diagnose as shared_diagnose
    return shared_diagnose(manifest, output)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def unpack(stream, layout):
    size = struct.calcsize("<" + layout)
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated COLMAP binary record")
    return struct.unpack("<" + layout, data)


def flat_name(name):
    if not name or name in (".", "..") or any(c in name for c in ("/", "\\", ":", "\0")):
        raise ValueError(f"Expected a flat, unambiguous image filename: {name!r}")
    return name


def read_cameras_binary(path):
    """Read only model 1 (PINHOLE); never discard a distortion coefficient."""
    cameras = {}
    with Path(path).open("rb") as stream:
        count, = unpack(stream, "Q")
        if not 1 <= count <= 10000:
            raise ValueError("Invalid COLMAP camera count")
        for _ in range(count):
            camera_id, model_id, width, height = unpack(stream, "iiQQ")
            if model_id != 1:
                raise ValueError(f"Only PINHOLE (model 1) is supported; camera {camera_id} has model {model_id}. Freeze an explicit undistortion policy before importing this source.")
            fx, fy, cx, cy = unpack(stream, "dddd")
            K = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
            validate_camera(K, np.eye(4))
            if camera_id <= 0 or camera_id in cameras or width < 1 or height < 1:
                raise ValueError("Invalid or repeated COLMAP camera ID/dimensions")
            cameras[camera_id] = {"id": camera_id, "model": "PINHOLE", "width": width,
                                  "height": height, "K_colmap": K.tolist()}
        if stream.read(1):
            raise ValueError("Trailing bytes in COLMAP cameras.bin")
    return cameras


def read_images_binary(path):
    """Read image identity and w2c; skip 2D observations without importing points."""
    images, ids = {}, set()
    file_size = Path(path).stat().st_size
    with Path(path).open("rb") as stream:
        count, = unpack(stream, "Q")
        if not 1 <= count <= 100000:
            raise ValueError("Invalid COLMAP image count")
        for _ in range(count):
            values = unpack(stream, "idddddddi")
            image_id, qvec, tvec, camera_id = values[0], values[1:5], values[5:8], values[8]
            encoded = bytearray()
            while True:
                value = stream.read(1)
                if not value:
                    raise ValueError("Truncated COLMAP image name")
                if value == b"\0":
                    break
                encoded.extend(value)
                if len(encoded) > 4096:
                    raise ValueError("Overlong COLMAP image name")
            name = flat_name(encoded.decode("utf-8"))
            qvec, tvec = np.asarray(qvec), np.asarray(tvec)
            if (not np.isfinite(qvec).all() or not np.isfinite(tvec).all()
                    or not np.isclose(np.linalg.norm(qvec), 1., rtol=0, atol=1e-5)):
                raise ValueError(f"Invalid COLMAP quaternion/translation: {name}")
            # COLMAP stores scalar-first quaternion and camera-from-world pose.
            w, x, y, z = qvec / np.linalg.norm(qvec)
            rotation = np.array([[1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
                                 [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
                                 [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)]])
            c2w = np.eye(4)
            c2w[:3, :3] = rotation.T
            c2w[:3, 3] = -rotation.T @ tvec
            validate_camera(np.eye(3), c2w)
            if image_id <= 0 or image_id in ids or name in images or camera_id <= 0:
                raise ValueError("Invalid/repeated COLMAP image identity")
            ids.add(image_id)
            observations, = unpack(stream, "Q")
            skip = observations * 24  # x,y float64 + point3D_id int64
            if skip > file_size - stream.tell():
                raise ValueError("Truncated COLMAP image observations")
            stream.seek(skip, 1)
            images[name] = {"id": image_id, "camera_id": camera_id, "c2w": c2w.tolist()}
        if stream.read(1):
            raise ValueError("Trailing bytes in COLMAP images.bin")
    return images


def resized_reference_K(camera, width, height):
    """Scale COLMAP half-integer coordinates, then convert to integer centers."""
    if width < 1 or height < 1:
        raise ValueError("Invalid prepared image dimensions")
    scale = np.diag([width / camera["width"], height / camera["height"], 1.])
    K = scale @ np.asarray(camera["K_colmap"], dtype=np.float64)
    K[0, 2] -= .5
    K[1, 2] -= .5
    validate_camera(K, np.eye(4))
    return K


def checked_file(root, path):
    value = project_path(path, "source asset", root=root)
    if Path(path).is_symlink() or not value.is_file() or value.stat().st_nlink != 1:
        raise ValueError(f"Expected an independent regular source file: {path}")
    return value


def prepare_scene(source, image_dir, scene_name, output, *, root=PROJECT_ROOT):
    root = Path(root).absolute()
    source = project_path(source, "Mip-NeRF 360 source", root=root)
    output = project_path(output, "prepared scene", root=root, must_exist=False)
    flat_name(scene_name)
    flat_name(image_dir)
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Prepared output must be separate from the read-only source")
    images_root = project_path(source / image_dir, "source images", root=root)
    camera_path = checked_file(root, source / "sparse/0/cameras.bin")
    pose_path = checked_file(root, source / "sparse/0/images.bin")
    cameras = read_cameras_binary(camera_path)
    images = read_images_binary(pose_path)
    names = sorted(images)
    present = {p.name for p in images_root.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    if present != set(names):
        raise ValueError(f"COLMAP/image names differ: missing={sorted(set(names)-present)[:8]}, extra={sorted(present-set(names))[:8]}")
    used_ids = {item["camera_id"] for item in images.values()}
    if len(used_ids) != 1 or not used_ids <= set(cameras):
        raise ValueError("The current shared-camera baseline requires exactly one source camera ID")
    camera = cameras[next(iter(used_ids))]
    records, sizes = [], set()
    for rank, name in enumerate(names):
        path = checked_file(root, images_root / name)
        with Image.open(path) as image:
            if image.mode != "RGB":
                raise ValueError(f"Expected RGB source image: {name}")
        integrity = image_integrity(path)
        sizes.add((integrity["width"], integrity["height"]))
        records.append((rank, name, path, integrity))
    if len(sizes) != 1:
        raise ValueError("All prepared views must have the same dimensions")
    width, height = next(iter(sizes))
    K = resized_reference_K(camera, width, height)
    protocol = llff_split_protocol()
    metadata = {str(camera_path): sha256(camera_path), str(pose_path): sha256(pose_path)}
    preprocessing = {"operation": "byte_preserving_copy", "source_image_directory": image_dir,
        "input_size": [width, height], "output_size": [width, height],
        "source_camera_size": [camera["width"], camera["height"]],
        "source_camera_model": "PINHOLE", "source_camera_id": camera["id"],
        "K_source_colmap": camera["K_colmap"], "K_output": K.tolist(),
        "pixel_conversion": "Scale COLMAP K by actual image/camera dimensions, then cx-=0.5, cy-=0.5",
        "distortion": "none in supplied PINHOLE camera; no undistortion performed",
        "policy": "Use supplied downsampled images without further resize, crop or enhancement"}
    lock = {"schema_version": 1, "scene": scene_name, "source": str(source),
            "source_metadata_sha256": metadata, "preprocessing": preprocessing,
            "split_protocol": protocol,
            "source_image_sha256": {name: hashes["image_sha256"] for _, name, _, hashes in records}}
    lock_path = output / "preparation-lock.json"
    if output.exists() and any(output.iterdir()) and not lock_path.exists():
        raise ValueError("Nonempty output lacks a preparation lock; choose a fresh output")
    if lock_path.exists() and json.loads(lock_path.read_text()) != lock:
        raise ValueError("Source/preprocessing/split changed; choose a fresh output")
    # Check cross-split integrity before creating outputs or copying any images.
    frames = []
    for rank, name, path, integrity in records:
        frames.append({"frame_id": rank, "name": name, "image_path": str(output / "images" / name),
            "source_path": str(path), "source_sha256": integrity["image_sha256"],
            "source_pixel_sha256": integrity["image_pixel_sha256"], **integrity,
            "K": K.tolist(), "K_ref": K.tolist(), "c2w": images[name]["c2w"],
            "c2w_ref": images[name]["c2w"], "source_colmap_image_id": images[name]["id"],
            "source_colmap_camera_id": images[name]["camera_id"]})
    frames, groups = assign_splits(frames, protocol)
    if groups["split_counts"]["train"] < 3 or groups["split_counts"]["test"] < 1:
        raise ValueError("Need at least three training images and one test image")
    output.mkdir(parents=True, exist_ok=True)
    write_immutable_json(lock_path, lock)
    image_output = output / "images"
    image_output.mkdir(exist_ok=True)
    if {p.name for p in image_output.iterdir()} - set(names):
        raise ValueError("Prepared image directory contains unexpected files")
    for frame in frames:
        target = project_path(frame["image_path"], "prepared image", root=root, must_exist=False)
        if not target.exists():
            shutil.copyfile(frame["source_path"], target)
        checked_file(root, target)
        if image_integrity(target) != {key: frame[key] for key in ("image_sha256", "image_pixel_sha256", "width", "height")}:
            raise ValueError(f"Prepared copy changed: {frame['name']}")
    manifest = {"schema_version": 2, "scene": scene_name, "width": width, "height": height,
        "K_ref": K.tolist(), "coordinate_system": "OpenCV: x right, y down, z forward; c2w",
        "pixel_coordinate_convention": "opencv_integer_centers", "source_root": str(source),
        "source_metadata_sha256": metadata, "preprocessing": preprocessing,
        "reference_provenance": {"kind": "dataset_provided_colmap_reference",
            "source": str(source / "sparse/0"), "pose_file": str(pose_path),
            "convention": "COLMAP wxyz world-to-camera inverted to OpenCV camera-to-world",
            "metric_units": "unspecified SfM reference units; do not label as meters",
            "measurement_provenance": "Dataset COLMAP reconstruction, not independently measured sensor ground truth",
            "reference_points_used": False},
        "split_protocol": protocol, "split_rule": protocol["group_rule"],
        "pixel_hash_algorithm": PIXEL_HASH_ALGORITHM, "content_group_audit": groups,
        "split_counts": groups["split_counts"], "excluded_count": 0,
        "usage_policy": "Only train RGB enters initialization/optimization. Supplied COLMAP K/poses are evaluation references; supplied points3D are not read.",
        "frames": frames}
    validate_split_content(frames, project_root=root, split_protocol=protocol)
    write_immutable_json(output / "scene.json", manifest)
    write_immutable_json(output / "splits.json", {s: [f["name"] for f in frames if f["split"] == s] for s in ("train", "val", "test")})
    write_immutable_json(output / "content-groups.json", groups)
    preflight = {"status": "complete", "scene": scene_name, "image_count": len(frames),
        "registered_reference_image_count": len(images), "source_camera_count": len(cameras),
        "used_camera_ids": sorted(used_ids), "split_counts": groups["split_counts"],
        "cross_split_content_groups": 0, "all_images_same_size": True,
        "prepared_images_byte_and_pixel_preserving": True, "reference_points_read": False,
        "training_reference_poses_valid": True, "no_quality_threshold_or_parameter_selection": True,
        "manifest_sha256": sha256(output / "scene.json")}
    diagnostics = output / "diagnostics"
    diagnostics.mkdir(exist_ok=True)
    geometry_path = diagnostics / "geometry.json"
    if not geometry_path.exists():
        diagnostic = diagnose(manifest, diagnostics)
        diagnostic["selected_convention"] = "OpenCV c2w obtained by inverting the supplied COLMAP w2c; image-only train-pair checks are diagnostic, not accuracy proof"
        write_immutable_json(geometry_path, diagnostic)
    write_immutable_json(output / "preflight.json", preflight)
    return preflight


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("P4_ROOT", str(PROJECT_ROOT))))
    parser.add_argument("--source", type=Path, required=True, help="Scene directory containing sparse/0 and images_2 or images_4")
    parser.add_argument("--image-dir", choices=("images_2", "images_4"), required=True)
    parser.add_argument("--scene", required=True, help="Unique scene identifier, e.g. mip360-counter")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.root.absolute()
    source = args.source if args.source.is_absolute() else root / args.source
    output = args.output if args.output.is_absolute() else root / args.output
    print(json.dumps(prepare_scene(source, args.image_dir, args.scene, output, root=root), indent=2))


if __name__ == "__main__":
    main()
