"""CPU fixtures for COLMAP reference import, image mapping and frozen LLFF split."""
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from p1_mip360_prepare import (prepare_scene, read_cameras_binary,
                               read_images_binary, resized_reference_K)


def camera_bytes(model=1):
    return struct.pack("<QiiQQdddd", 1, 7, model, 15, 11, 100., 110., 7.5, 5.5)


def image_bytes(names, quaternion=None, camera_id=7):
    q = quaternion if quaternion is not None else [2 ** -.5, 0., 0., 2 ** -.5]
    output = bytearray(struct.pack("<Q", len(names)))
    for index, name in enumerate(names):
        # IDs and file order deliberately differ from lexicographic image order.
        output.extend(struct.pack("<idddddddi", 100 + index * 3, *q, 1., 2., 3., camera_id))
        output.extend(name.encode() + b"\0")
        output.extend(struct.pack("<Qddq", 1, .5, .5, -1))
    return bytes(output)


class Mip360ImportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.source = self.root / "source"
        self.output = self.root / "prepared"
        self.images = self.source / "images_2"
        self.sparse = self.source / "sparse/0"
        self.images.mkdir(parents=True)
        self.sparse.mkdir(parents=True)
        self.names = [f"view_{i:03d}.png" for i in range(17)]
        for i, name in enumerate(self.names):
            Image.new("RGB", (7, 5), (i, 2 * i, 3 * i)).save(self.images / name)
        (self.sparse / "cameras.bin").write_bytes(camera_bytes())
        (self.sparse / "images.bin").write_bytes(image_bytes(list(reversed(self.names))))
        (self.sparse / "points3D.bin").write_bytes(b"Not a valid point cloud: importer must never parse this")

    def tearDown(self):
        self.temporary.cleanup()

    def prepare(self):
        with patch("p1_mip360_prepare.diagnose", return_value={"warnings": [], "pairs": []}):
            return prepare_scene(self.source, "images_2", "mip360-fixture", self.output, root=self.root)

    def test_pose_scalar_first_world_to_camera_and_observation_skip(self):
        images = read_images_binary(self.sparse / "images.bin")
        pose = np.asarray(images[self.names[0]]["c2w"])
        expected_R = [[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]]
        np.testing.assert_allclose(pose[:3, :3], expected_R, atol=1e-12)
        np.testing.assert_allclose(pose[:3, 3], [-2., 1., -3.], atol=1e-12)
        self.assertEqual(images[self.names[0]]["id"], 148)

    def test_actual_size_scaling_precedes_half_pixel_conversion(self):
        camera = read_cameras_binary(self.sparse / "cameras.bin")[7]
        K = resized_reference_K(camera, 7, 5)
        np.testing.assert_allclose(K, [[100 * 7 / 15, 0, 3], [0, 50, 2], [0, 0, 1]])
        # Pixel projection obeys COLMAP rescaling then integer-center conversion.
        point = np.array([.25, -.1, 2.])
        raw = np.asarray(camera["K_colmap"]) @ point
        expected = raw[:2] / raw[2] * [7 / 15, 5 / 11] - .5
        actual = K @ point
        np.testing.assert_allclose(actual[:2] / actual[2], expected, atol=1e-12)

    def test_import_sorted_identity_independent_copies_and_idempotence(self):
        summary = self.prepare()
        self.assertEqual(summary["split_counts"], {"train": 14, "val": 0, "test": 3})
        manifest_path = self.output / "scene.json"
        original_bytes = manifest_path.read_bytes()
        manifest = json.loads(original_bytes)
        self.assertEqual([f["name"] for f in manifest["frames"]], self.names)
        self.assertEqual([f["frame_id"] for f in manifest["frames"]], list(range(17)))
        self.assertEqual([f["name"] for f in manifest["frames"] if f["split"] == "test"], self.names[::8])
        self.assertTrue(all(f["sparse_input"] is False for f in manifest["frames"]))
        self.assertFalse(manifest["reference_provenance"]["reference_points_used"])
        for frame in manifest["frames"]:
            target = Path(frame["image_path"])
            self.assertFalse(target.is_symlink())
            self.assertEqual(target.stat().st_nlink, 1)
            self.assertEqual(target.read_bytes(), Path(frame["source_path"]).read_bytes())
            self.assertEqual(frame["image_pixel_sha256"], frame["source_pixel_sha256"])
        self.assertEqual(self.prepare(), summary)
        self.assertEqual(manifest_path.read_bytes(), original_bytes)

    def test_distortion_model_is_not_silently_dropped(self):
        (self.sparse / "cameras.bin").write_bytes(camera_bytes(model=2))
        with self.assertRaisesRegex(ValueError, "Only PINHOLE"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_filename_mapping_missing_and_unexpected_are_rejected(self):
        (self.images / self.names[0]).rename(self.images / "unexpected.png")
        with self.assertRaisesRegex(ValueError, "COLMAP/image names differ"):
            self.prepare()

    def test_reject_duplicate_image_names_invalid_quaternion_and_truncation(self):
        path = self.sparse / "images.bin"
        for data, message in [(image_bytes(["a.png", "a.png"]), "repeated"),
                              (image_bytes(["a.png"], quaternion=[0, 0, 0, 0]), "quaternion"),
                              (image_bytes(["../a.png"]), "flat"),
                              (image_bytes(["a.png"])[:-1], "Truncated")]:
            with self.subTest(message=message):
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, message):
                    read_images_binary(path)

    def test_unknown_camera_and_inconsistent_image_size_rejected(self):
        (self.sparse / "images.bin").write_bytes(image_bytes(self.names, camera_id=9))
        with self.assertRaisesRegex(ValueError, "one source camera"):
            self.prepare()
        (self.sparse / "images.bin").write_bytes(image_bytes(self.names))
        Image.new("RGB", (8, 5), (30, 40, 50)).save(self.images / self.names[-1])
        with self.assertRaisesRegex(ValueError, "same dimensions"):
            self.prepare()

    def test_cross_split_duplicates_rejected_before_writing_outputs(self):
        shutil.copyfile(self.images / self.names[0], self.images / self.names[1])
        with self.assertRaisesRegex(ValueError, "cross|leak|split"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_source_changes_and_prepared_copy_changes_are_rejected(self):
        self.prepare()
        Image.new("RGB", (7, 5), (200, 100, 50)).save(self.output / "images" / self.names[0])
        with self.assertRaisesRegex(ValueError, "Prepared copy changed"):
            self.prepare()
        shutil.copyfile(self.images / self.names[0], self.output / "images" / self.names[0])
        Image.new("RGB", (7, 5), (199, 100, 50)).save(self.images / self.names[0])
        with self.assertRaisesRegex(ValueError, "Source/preprocessing/split changed"):
            self.prepare()

    def test_output_must_not_overlap_source(self):
        with self.assertRaisesRegex(ValueError, "separate"):
            prepare_scene(self.source, "images_2", "mip360-fixture", self.source / "prepared", root=self.root)


if __name__ == "__main__":
    unittest.main()
