"""CPU geometry tests for the frozen DA3-to-Part1 boundary; no model/GPU imports."""
import sys
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from p1_da3_initialize import (camera_from_prediction, expected_processed_size,
                              prediction_to_geometry, verify_assets,
                              MODEL_REPO, SOURCE_COMMIT, CHECKPOINT_REVISION,
                              parse_args, validate_smoke_output, decoder_settings,
                              array_fingerprint_and_stats)
from p1_colmap_io import normalize_scene_gauge


class Da3GeometryTests(unittest.TestCase):
    def test_ray_is_an_explicit_single_variable_and_keeps_main_default(self):
        root = Path(__file__).resolve().parents[1]
        required = ["--scene", "scene.json", "--output", "initialization/main/da3",
                    "--checkpoint", "checkpoint", "--checkpoint-lock", "lock.json"]
        self.assertEqual(parse_args(required).pose_decoder, "camera")
        self.assertEqual(parse_args(required + ["--pose-decoder", "ray"]).pose_decoder, "ray")
        camera = decoder_settings(root, root / "initialization/main/da3", "camera")
        ray = decoder_settings(root, root / "initialization/da3-ray/re10k-1", "ray")
        self.assertEqual({key for key in camera if camera[key] != ray[key]}, {"use_ray_pose"})
        self.assertFalse(camera["use_ray_pose"])
        self.assertTrue(ray["use_ray_pose"])
        with self.assertRaisesRegex(ValueError, "separate.*ray"):
            decoder_settings(root, root / "initialization/main/da3", "ray")

    def test_raw_fingerprint_preserves_values_and_handles_noncontiguous_nonfinite_data(self):
        source = np.array([[[1., 2., np.nan], [4., 5., np.inf]],
                           [[-1., 0., 2.], [3., 4., 5.]]], dtype=np.float32)
        value = source[:, :, ::-1]  # Noncontiguous frame views must hash in logical C order.
        before = source.copy()
        result = array_fingerprint_and_stats(value, sample_limit=5)
        self.assertEqual(result["sha256_c_order_bytes"], hashlib.sha256(value.tobytes(order="C")).hexdigest())
        finite = value[np.isfinite(value)]
        self.assertEqual(result["finite_count"], 10)
        self.assertEqual(result["nan_count"], 1)
        self.assertEqual(result["inf_count"], 1)
        self.assertAlmostEqual(result["mean"], float(finite.mean()), places=6)
        self.assertAlmostEqual(result["std"], float(finite.std()), places=6)
        self.assertLessEqual(result["sampled_quantiles"]["sample_count"], 5)
        np.testing.assert_array_equal(source, before)

    def test_smoke_is_explicit_and_cannot_use_main_output_path(self):
        required = ["--scene", "scene.json", "--output", "initialization/main/da3",
                    "--checkpoint", "checkpoint", "--checkpoint-lock", "lock.json"]
        self.assertEqual(parse_args(required).smoke_frames, 0)
        self.assertEqual(parse_args(required + ["--smoke-frames", "3"]).smoke_frames, 3)
        root = Path(__file__).resolve().parents[1]
        self.assertFalse(validate_smoke_output(root, root / "initialization/main/da3", 0))
        self.assertTrue(validate_smoke_output(root, root / "initialization/da3-smoke/scene", 3))
        with self.assertRaisesRegex(ValueError, "separate.*smoke"):
            validate_smoke_output(root, root / "initialization/main/da3", 3)

    def test_waymo_resize_and_w2c_conversion_preserve_projection(self):
        frame = {"name": "000001.png", "width": 1920, "height": 1280}
        self.assertEqual(expected_processed_size(1920, 1280), (504, 336))
        self.assertEqual(expected_processed_size(256, 256), (504, 504))
        native_K = np.array([[1300., 0, 959.5], [0, 1310., 639.5], [0, 0, 1.]])
        resize = np.diag([504 / 1920, 336 / 1280, 1.])
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("xyz", [.2, -.3, .1]).as_matrix()
        pose[:3, 3] = [3, -2, 1]
        camera, actual_resize = camera_from_prediction(frame, resize @ native_K, np.linalg.inv(pose)[:3], 504, 336)
        np.testing.assert_allclose(camera["K"], native_K)
        np.testing.assert_allclose(camera["c2w"], pose, atol=1e-12)
        np.testing.assert_allclose(actual_resize, resize)
        world = np.array([[1., 2., 6.], [-2., 1., 8.]])
        local = (world - pose[:3, 3]) @ pose[:3, :3]
        pixel = local @ native_K.T
        pixel = pixel / pixel[:, 2:]
        net_pixel = local @ (resize @ native_K).T
        net_pixel = net_pixel / net_pixel[:, 2:]
        np.testing.assert_allclose(pixel @ resize.T, net_pixel)

    @staticmethod
    def fixture():
        size = 504
        frames = [{"name": f"{i:06d}.png", "width": 256, "height": 256} for i in range(3)]
        K = np.array([[420., 0, 251.5], [0, 415., 251.5], [0, 0, 1.]])
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        poses[:, 0, 3] = [0., .5, 1.]
        yy, xx = np.indices((size, size))
        depth = np.repeat((2. + xx / 1000)[None], 3, axis=0)
        confidence = np.repeat((yy + xx / size)[None], 3, axis=0)
        colors = np.stack([xx % 256, yy % 256, np.full_like(xx, 123)], axis=-1).astype(np.uint8)
        prediction = SimpleNamespace(depth=depth, conf=confidence,
            intrinsics=np.repeat(K[None], 3, axis=0), extrinsics=np.linalg.inv(poses)[:, :3],
            processed_images=np.repeat(colors[None], 3, axis=0))
        return frames, prediction

    def test_sampled_depth_color_and_scale_remain_geometrically_consistent(self):
        frames, prediction = self.fixture()
        prediction.depth[:, 0, 0] = np.nan
        prediction.depth[:, 0, 1] = -1
        prediction.conf[:, 1, 0] = np.inf
        cameras, xyz, rgb, filtering = prediction_to_geometry(frames, prediction, max_points=301)
        self.assertEqual(filtering["sampled_points_per_frame"], [101, 100, 100])
        self.assertEqual(xyz.shape, (301, 3))
        self.assertTrue(np.isfinite(xyz).all())
        offset = 0
        for index, count in enumerate(filtering["sampled_points_per_frame"]):
            pose = np.asarray(cameras[index]["c2w"])
            local = (xyz[offset:offset + count] - pose[:3, 3]) @ pose[:3, :3]
            pixels = local @ prediction.intrinsics[index].T
            pixels = pixels[:, :2] / pixels[:, 2:]
            rounded = np.rint(pixels).astype(int)
            np.testing.assert_allclose(pixels, rounded, atol=1e-10)
            xs, ys = rounded.T
            np.testing.assert_allclose(local[:, 2], prediction.depth[index, ys, xs])
            np.testing.assert_array_equal(rgb[offset:offset + count], prediction.processed_images[index, ys, xs])
            self.assertTrue((prediction.conf[index, ys, xs] >= filtering["per_frame_thresholds"][index]).all())
            offset += count
        normalized_cameras, normalized_xyz, _ = normalize_scene_gauge(cameras, xyz)
        before = np.linalg.inv(np.asarray(cameras[0]["c2w"]))
        after = np.linalg.inv(np.asarray(normalized_cameras[0]["c2w"]))
        points_before = xyz @ before[:3, :3].T + before[:3, 3]
        points_after = normalized_xyz @ after[:3, :3].T + after[:3, 3]
        np.testing.assert_allclose(points_before[:, :2] / points_before[:, 2:],
                                   points_after[:, :2] / points_after[:, 2:], atol=1e-10)

    def test_invalid_camera_and_loader_transform_are_rejected(self):
        frame = {"name": "f.png", "width": 1920, "height": 1280}
        with self.assertRaisesRegex(ValueError, "processed dimensions"):
            camera_from_prediction(frame, np.eye(3), np.eye(4), 504, 504)
        bad_pose = np.eye(4)
        bad_pose[0, 0] = -1
        with self.assertRaisesRegex(ValueError, "proper rotation"):
            camera_from_prediction(frame, np.eye(3), bad_pose, 504, 336)
        bad_K = np.eye(3)
        bad_K[0, 0] = -1
        with self.assertRaisesRegex(ValueError, "pinhole intrinsics"):
            camera_from_prediction(frame, bad_K, np.eye(4), 504, 336)

    def test_missing_frames_or_invalid_depth_cannot_produce_partial_success(self):
        frames, prediction = self.fixture()
        prediction.conf = prediction.conf[:-1]
        with self.assertRaisesRegex(ValueError, "every training image"):
            prediction_to_geometry(frames, prediction)
        frames, prediction = self.fixture()
        prediction.depth[1] = np.nan
        with self.assertRaisesRegex(ValueError, "No valid DA3 depth"):
            prediction_to_geometry(frames, prediction)

    def test_asset_verification_records_unread_gitlink_and_rejects_changed_weight(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="da3-assets-", dir=project / "tmp") as folder:
            root = Path(folder).resolve()
            source, checkpoint = root / "source", root / "checkpoint"
            source.mkdir()
            checkpoint.mkdir()
            (source / "api.py").write_text("# isolated CPU asset fixture\n", encoding="utf-8")
            records = []
            for name, content in (("config.json", b"{}"), ("model.safetensors", b"test fixture bytes")):
                (checkpoint / name).write_bytes(content)
                records.append({"file": name, "size_bytes": len(content),
                                "sha256": hashlib.sha256(content).hexdigest()})
            lock = root / "lock.json"
            lock.write_text(json.dumps({"repo": MODEL_REPO, "source_commit": SOURCE_COMMIT,
                "revision": CHECKPOINT_REVISION, "files": records}), encoding="utf-8")
            gitlink = "6aede13a3f6c25750bf7fde10209c06cb73060bb"
            index = (f"100644 {'a' * 40} 0\tapi.py\0"
                     f"160000 {gitlink} 0\tda3_streaming/loop_utils/salad\0").encode()
            # The unused submodule is deliberately absent: the initializer must
            # neither read it as a regular file nor attempt to acquire it.
            with patch("p1_da3_initialize.subprocess.check_output", side_effect=[SOURCE_COMMIT, "", index]):
                _, _, result = verify_assets(root, source, checkpoint, lock)
            self.assertEqual(result["unused_submodule_gitlinks"], {"da3_streaming/loop_utils/salad": gitlink})
            self.assertEqual(set(result["tracked_file_sha256"]), {"api.py"})
            (checkpoint / "model.safetensors").write_bytes(b"changed same length")
            with patch("p1_da3_initialize.subprocess.check_output", side_effect=[SOURCE_COMMIT, "", index]):
                with self.assertRaisesRegex(ValueError, "checkpoint hash/size mismatch"):
                    verify_assets(root, source, checkpoint, lock)


if __name__ == "__main__":
    unittest.main()
