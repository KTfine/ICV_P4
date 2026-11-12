import hashlib
import json
import os
from pathlib import Path
import sys
import struct
import tempfile
import unittest

import numpy as np
from PIL import Image, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from p1_train_support import (fit_similarity, project_path, projection_from_intrinsics, read_protocol,
                              reference_camera_in_prediction, validate_split_content)
from p1_split import assign_splits, split_protocol


def rotation_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class AlignmentTests(unittest.TestCase):
    def make_poses(self, centers):
        poses = np.repeat(np.eye(4)[None], len(centers), axis=0)
        poses[:, :3, 3] = centers
        return poses

    def transform(self, poses, scale, rotation, translation):
        result = poses.copy()
        result[:, :3, :3] = rotation[None] @ poses[:, :3, :3]
        result[:, :3, 3] = scale * (poses[:, :3, 3] @ rotation.T) + translation
        return result

    def test_similarity_and_heldout_inverse(self):
        pred = self.make_poses(np.random.default_rng(7).normal(size=(20, 3)))
        rotation, scale, translation = rotation_y(0.8), 3.2, np.array([7., -4., 1.])
        ref = self.transform(pred, scale, rotation, translation)
        fit = fit_similarity(pred, ref)
        self.assertAlmostEqual(fit["scale"], scale)
        self.assertLess(fit["ate_rmse_reference_units"], 1e-12)
        np.testing.assert_allclose(fit["rotation"], rotation, atol=1e-12)
        heldout = self.make_poses([[9, 3, 2]])
        heldout[:, :3, :3] = rotation_y(-0.3)
        transformed = self.transform(heldout, scale, rotation, translation)
        np.testing.assert_allclose(reference_camera_in_prediction(transformed[0], fit), heldout[0], atol=1e-12)

    def test_collinear_orientation_resolves_roll(self):
        pred = self.make_poses([[0, 0, i] for i in range(10)])
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]])
        ref = self.transform(pred, 2.5, rotation, np.array([3., 4., 5.]))
        fit = fit_similarity(pred, ref)
        self.assertIn("collinear", fit["method"])
        np.testing.assert_allclose(fit["rotation"], rotation, atol=1e-12)
        self.assertLess(fit["rotation_mean_deg"], 1e-6)

    def test_stationary_scale_rejected(self):
        pose = self.make_poses(np.zeros((3, 3)))
        with self.assertRaisesRegex(ValueError, "Stationary"):
            fit_similarity(pose, pose)

    def test_projection_matches_opencv_offcenter(self):
        K = np.array([[620., 0, 299.4], [0, 610, 211.7], [0, 0, 1.]])
        points = np.array([[0., 0., 2., 1.], [0.2, -0.4, 3., 1.], [-1., 0.1, 5., 1.]])
        clip = points @ projection_from_intrinsics(K, 640, 480).T
        ndc = clip[:, :2] / clip[:, 3:4]
        pixels = ((ndc + 1) * np.array([640, 480]) - 1) / 2
        direct = points[:, :3] @ K.T
        direct = direct[:, :2] / direct[:, 2:3]
        np.testing.assert_allclose(pixels, direct, atol=1e-5)

    def test_test_camera_leak_rejected(self):
        temporary_root = Path(__file__).resolve().parents[1] / "tmp" / "alignment-tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            path = Path(directory)
            frames = [{"name": f"{i}.png", "split": "train" if i < 3 else "test", "c2w": pose.tolist()}
                      for i, pose in enumerate(self.make_poses([[0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 1, 0]]))]
            (path / "scene.json").write_text(json.dumps({"frames": frames}))
            (path / "cameras.json").write_text(json.dumps({"cameras": [{"name": f["name"], "c2w": f["c2w"]} for f in frames]}))
            with self.assertRaisesRegex(ValueError, "non-training"):
                read_protocol(path / "scene.json", path, project_root=path)

    def test_external_resource_path_rejected(self):
        root = Path(__file__).resolve().parents[1]
        with self.assertRaisesRegex(ValueError, "new project"):
            project_path(root.parent / "outside.txt", root=root, must_exist=False)

    def test_parent_traversal_rejected(self):
        root = Path(__file__).resolve().parents[1]
        with self.assertRaisesRegex(ValueError, "new project"):
            project_path(root / ".." / "outside.txt", root=root, must_exist=False)

    @unittest.skipIf(os.name == "nt", "Windows sandbox denies hard-link creation")
    def test_hard_link_resource_rejected(self):
        temporary_root = Path(__file__).resolve().parents[1] / "tmp" / "alignment-tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            root = Path(directory)
            original = root / "original.txt"
            original.write_text("fixture")
            linked = root / "linked.txt"
            os.link(original, linked)
            with self.assertRaisesRegex(ValueError, "hard link"):
                project_path(linked, root=root)

    @unittest.skipIf(os.name == "nt", "Windows symbolic links can require administrator privileges")
    def test_symlink_escape_rejected(self):
        temporary_root = Path(__file__).resolve().parents[1] / "tmp" / "alignment-tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            outer = Path(directory)
            root = outer / "new-project"
            root.mkdir()
            outside = outer / "outside.txt"
            outside.write_text("fixture")
            linked = root / "escape.txt"
            linked.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "symlink escapes"):
                project_path(linked, root=root)


class ContentIsolationTests(unittest.TestCase):
    def setUp(self):
        temporary_root = Path(__file__).resolve().parents[1] / "tmp" / "alignment-tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def frame(self, name, split, color=(10, 20, 30), *, pixel_hash=True, metadata=None):
        path = self.root / name
        picture = Image.new("RGB", (2, 3), color)
        pnginfo = PngImagePlugin.PngInfo()
        if metadata is not None:
            pnginfo.add_text("encoding_fixture", metadata)
        picture.save(path, pnginfo=pnginfo)
        frame = {"name": name, "split": split, "image_path": str(path),
                 "width": 2, "height": 3, "c2w": np.eye(4).tolist(),
                 "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        if pixel_hash:
            frame["image_pixel_sha256"] = hashlib.sha256(
                b"P4_RGB8_V1\0" + struct.pack(">II", 2, 3) + picture.tobytes()).hexdigest()
        return frame

    def test_identical_file_rejected_between_every_pair_of_splits(self):
        for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
            with self.subTest(first=first, second=second):
                frames = [self.frame("a.png", first), self.frame("b.png", second)]
                with self.assertRaisesRegex(ValueError, "Content leakage.*image_sha256"):
                    validate_split_content(frames, project_root=self.root)

    def test_reencoded_pixels_rejected_with_or_without_declared_pixel_hash(self):
        for pixel_hash in (True, False):
            with self.subTest(pixel_hash=pixel_hash):
                frames = [self.frame("a.png", "train", pixel_hash=pixel_hash, metadata="first"),
                          self.frame("b.png", "test", pixel_hash=pixel_hash, metadata="second")]
                self.assertNotEqual(frames[0]["image_sha256"], frames[1]["image_sha256"])
                with self.assertRaisesRegex(ValueError, "Content leakage"):
                    validate_split_content(frames, project_root=self.root)

    def test_same_partition_duplicates_and_byte_only_legacy_manifest_allowed(self):
        frames = [self.frame("a.png", "train", pixel_hash=False),
                  self.frame("b.png", "train", pixel_hash=False),
                  self.frame("v.png", "val", (1, 2, 3), pixel_hash=False),
                  self.frame("t.png", "test", (4, 5, 6), pixel_hash=False)]
        validate_split_content(frames, project_root=self.root)

    def test_missing_or_invalid_byte_hash_rejected(self):
        valid = self.frame("a.png", "train")
        missing = dict(valid)
        del missing["image_sha256"]
        with self.assertRaisesRegex(ValueError, "Missing required image_sha256"):
            validate_split_content([missing], project_root=self.root)
        for value in (None, "", "not-a-sha", "z" * 64):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "Invalid image_sha256"):
                    validate_split_content([{**valid, "image_sha256": value}], project_root=self.root)

    def test_changed_image_and_false_pixel_hash_rejected(self):
        frame = self.frame("a.png", "train")
        with self.assertRaisesRegex(ValueError, "changed.*image_pixel_sha256"):
            validate_split_content([{**frame, "image_pixel_sha256": "0" * 64}], project_root=self.root)
        Image.new("RGB", (2, 3), (90, 80, 70)).save(frame["image_path"])
        with self.assertRaisesRegex(ValueError, "changed.*image_sha256"):
            validate_split_content([frame], project_root=self.root)

    def test_shared_protocol_entry_rejects_leaked_manifest(self):
        frames = [self.frame("a.png", "train"), self.frame("b.png", "test")]
        (self.root / "scene.json").write_text(json.dumps({"frames": frames}))
        (self.root / "cameras.json").write_text(json.dumps({"cameras": [
            {"name": frames[0]["name"], "c2w": frames[0]["c2w"]}]}))
        with self.assertRaisesRegex(ValueError, "Content leakage"):
            read_protocol(self.root / "scene.json", self.root, project_root=self.root)

    def test_shared_protocol_entry_accepts_isolated_manifest(self):
        frames = [self.frame(f"{i}.png", split, (i, 20, 30))
                  for i, split in enumerate(("train", "train", "train", "val", "test"))]
        for frame, center in zip(frames, ((0, 0, 0), (1, 0, 0), (2, 1, 0), (3, 1, 0), (4, 1, 0))):
            pose = np.eye(4)
            pose[:3, 3] = center
            frame["c2w"] = pose.tolist()
        (self.root / "scene.json").write_text(json.dumps({"frames": frames}))
        (self.root / "cameras.json").write_text(json.dumps({"cameras": [
            {"name": f["name"], "c2w": f["c2w"]} for f in frames if f["split"] == "train"]}))
        _, _, train_frames, alignment, registration = read_protocol(
            self.root / "scene.json", self.root, project_root=self.root)
        self.assertEqual(len(train_frames), 3)
        self.assertAlmostEqual(registration["registration_rate"], 1.0)
        self.assertLess(alignment["ate_rmse_reference_units"], 1e-12)

    def fixed_frames(self):
        colors = list(range(12))
        colors[4] = colors[5]
        colors[7] = colors[8]
        raw = []
        for index, color in enumerate(colors):
            frame = self.frame(f"{index:05d}.png", "train", (color, 20, 30))
            frame["frame_id"] = index
            pose = np.eye(4)
            pose[:3, 3] = [index, index % 3, 0]
            frame["c2w"] = pose.tolist()
            raw.append(frame)
        protocol = split_protocol("fixed-holdout", 8, 30)
        return assign_splits(raw, protocol)[0], protocol

    def test_fixed_holdout_exclusions_validate_without_entering_training(self):
        frames, protocol = self.fixed_frames()
        validate_split_content(frames, project_root=self.root, split_protocol=protocol)
        self.assertEqual([f["frame_id"] for f in frames if f["split"] == "excluded"], [4, 7])
        (self.root / "scene.json").write_text(json.dumps({"frames": frames, "split_protocol": protocol}))
        cameras = [{"name": f["name"], "c2w": f["c2w"]} for f in frames if f["split"] == "train"]
        (self.root / "cameras.json").write_text(json.dumps({"cameras": cameras}))
        _, _, train, _, registration = read_protocol(self.root / "scene.json", self.root, project_root=self.root)
        self.assertEqual(len(train), 8)
        self.assertEqual(registration["requested_training_cameras"], 8)
        self.assertEqual(registration["registered_training_cameras"], 8)
        self.assertEqual([f["frame_id"] for f in frames if f["split"] == "val"], [8])
        self.assertEqual([f["frame_id"] for f in frames if f["split"] == "test"], [5])

    def test_exclusion_requires_protocol_and_exact_heldout_relationship(self):
        frames, protocol = self.fixed_frames()
        with self.assertRaisesRegex(ValueError, "require.*fixed-holdout"):
            validate_split_content(frames, project_root=self.root)
        for change in ({"exclusion_reason": "arbitrary"}, {"nominal_split": "val"},
                       {"sparse_input": True}, {"duplicate_of_heldout_names": []},
                       {"duplicate_of_heldout_names": ["00008.png"]}):
            with self.subTest(change=change):
                broken = [dict(f) for f in frames]
                broken[4].update(change)
                with self.assertRaises(ValueError):
                    validate_split_content(broken, project_root=self.root, split_protocol=protocol)
        broken = [dict(f) for f in frames]
        broken[3].update(split="excluded", nominal_split="train", sparse_input=False,
                         exclusion_reason="duplicate_of_heldout", duplicate_of_heldout_names=["00005.png"])
        with self.assertRaises(ValueError):
            validate_split_content(broken, project_root=self.root, split_protocol=protocol)

    def test_excluded_files_are_still_hashed_and_cannot_be_initialized(self):
        frames, protocol = self.fixed_frames()
        (self.root / "scene.json").write_text(json.dumps({"frames": frames, "split_protocol": protocol}))
        cameras = [{"name": f["name"], "c2w": f["c2w"]} for f in frames if f["split"] in ("train", "excluded")]
        (self.root / "cameras.json").write_text(json.dumps({"cameras": cameras}))
        with self.assertRaisesRegex(ValueError, "non-training"):
            read_protocol(self.root / "scene.json", self.root, project_root=self.root)
        Image.new("RGB", (2, 3), (99, 88, 77)).save(frames[4]["image_path"])
        with self.assertRaisesRegex(ValueError, "changed.*image_sha256"):
            validate_split_content(frames, project_root=self.root, split_protocol=protocol)

    def test_fixed_holdout_rejects_moved_anchors_and_false_sparse_flags(self):
        frames, protocol = self.fixed_frames()
        moved = [dict(f) for f in frames]
        moved[8].update(split="train", nominal_split="train")
        moved[7].update(split="train")
        with self.assertRaisesRegex(ValueError, "frozen fixed-holdout"):
            validate_split_content(moved, project_root=self.root, split_protocol=protocol)
        false_sparse = [dict(f) for f in frames]
        false_sparse[0]["sparse_input"] = False
        with self.assertRaisesRegex(ValueError, "frozen fixed-holdout.*sparse_input"):
            validate_split_content(false_sparse, project_root=self.root, split_protocol=protocol)


if __name__ == "__main__":
    unittest.main()
