"""CPU-only checks for the separately labelled calibrated COLMAP control."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from p1_initialize import (calibrated_train_frames, colmap_intrinsic_parameters,
                           configure_intrinsic_refinement, configure_colmap_initial_pair,
                           parse_args, validate_colmap_initial_pair,
                           validate_colmap_intrinsics_mode)


class KnownIntrinsicsTests(unittest.TestCase):
    def fixture(self, fx=2073.314557299545, fy=None):
        fy = fx if fy is None else fy
        K = [[fx, 0., 960.], [0., fy, 640.], [0., 0., 1.]]
        frames = [{"name": f"{i:06d}.png", "width": 1920, "height": 1280,
                   "image_path": f"unused/{i:06d}.png"} for i in range(3)]
        # Calibration extraction must neither consume poses nor inspect held-out K.
        class PoisonPose:
            def __array__(self, *args, **kwargs):
                raise AssertionError("Reference poses must not enter initialization")
        scene = {"preprocessing": {"K_output": K}, "frames": [
            {**f, "split": "train", "K": deepcopy(K), "K_ref": deepcopy(K),
             "c2w": PoisonPose(), "c2w_ref": PoisonPose()} for f in frames] + [
            {"name": "heldout.png", "split": "test", "K": "invalid held-out data",
             "K_ref": "invalid held-out data", "c2w_ref": PoisonPose()}]}
        return K, scene, frames

    def args(self, *extra):
        return parse_args(["--scene", "unused.json", "--method", "colmap", *extra])

    def test_default_baseline_has_identical_reader_values_and_no_calibration_access(self):
        args = self.args()
        self.assertEqual(args.colmap_intrinsics, "estimate")
        frames = [{"width": 256, "height": 256, "calibrated_K": "must not inspect"}]
        params, provenance = colmap_intrinsic_parameters(args, frames)
        self.assertEqual(params, "307.2,128.0,128.0")
        self.assertFalse(provenance["reference_intrinsics_used"])
        self.assertFalse(provenance["reference_poses_used"])
        args.colmap_camera_model = "PINHOLE"
        self.assertEqual(colmap_intrinsic_parameters(args, frames)[0], "307.2,307.2,128.0,128.0")
        mapping = SimpleNamespace(mapper=SimpleNamespace(abs_pose_refine_focal_length=True,
                                                        abs_pose_refine_extra_params=True))
        configure_intrinsic_refinement(mapping, "estimate")
        self.assertTrue(mapping.ba_refine_focal_length)
        self.assertFalse(mapping.ba_refine_principal_point)
        self.assertFalse(mapping.ba_refine_extra_params)
        self.assertTrue(mapping.mapper.abs_pose_refine_extra_params)  # Original serialization retained.

    def test_known_K_projection_roundtrip_has_no_half_pixel_shift(self):
        K, scene, frames = self.fixture()
        calibrated = calibrated_train_frames(scene, frames)
        self.assertTrue(all(set(f) == set(frames[0]) | {"calibrated_K"} for f in calibrated))
        args = self.args("--colmap-intrinsics", "known-fixed", "--output", "control")
        params, provenance = colmap_intrinsic_parameters(args, calibrated)
        focal, cx, cy = map(float, params.split(","))
        exported = np.array([[focal, 0., cx - .5], [0., focal, cy - .5], [0., 0., 1.]])
        points = np.array([[0., 0., 2.], [1.5, -1., 4.], [-3., 2., 12.]])
        expected = points @ np.asarray(K).T
        actual = points @ exported.T
        np.testing.assert_allclose(actual[:, :2] / actual[:, 2:],
                                   expected[:, :2] / expected[:, 2:], atol=1e-12)
        self.assertEqual((cx, cy), (960.5, 640.5))
        self.assertEqual(provenance["comparison_role"], "auxiliary_calibration_assisted")
        self.assertTrue(provenance["reference_intrinsics_used"])
        self.assertFalse(provenance["reference_poses_used"])

    def test_non_square_calibration_requires_explicit_pinhole_without_averaging(self):
        K, scene, frames = self.fixture(2000., 2050.)
        calibrated = calibrated_train_frames(scene, frames)
        args = self.args("--colmap-intrinsics", "known-fixed", "--output", "control")
        with self.assertRaisesRegex(ValueError, "select.*PINHOLE"):
            colmap_intrinsic_parameters(args, calibrated)
        args.colmap_camera_model = "PINHOLE"
        self.assertEqual(colmap_intrinsic_parameters(args, calibrated)[0], "2000.0,2050.0,960.5,640.5")

    def test_mismatched_prepared_and_reference_K_rejected(self):
        _, scene, frames = self.fixture()
        scene["frames"][1]["K_ref"][0][0] += 1.
        with self.assertRaisesRegex(ValueError, "K and K_ref disagree"):
            calibrated_train_frames(scene, frames)

    def test_time_varying_or_wrong_preprocessing_K_rejected(self):
        _, scene, frames = self.fixture()
        for key in ("K", "K_ref"):
            scene["frames"][1][key][0][0] += 1.
        with self.assertRaisesRegex(ValueError, "identical training intrinsics"):
            calibrated_train_frames(scene, frames)
        _, scene, frames = self.fixture()
        scene["preprocessing"]["K_output"][0][2] -= .5
        with self.assertRaisesRegex(ValueError, "preprocessing K_output"):
            calibrated_train_frames(scene, frames)

    def test_invalid_missing_or_skewed_calibration_rejected(self):
        for invalid in ([[1, 0], [0, 1]], [[-1, 0, 0], [0, 1, 0], [0, 0, 1]],
                        [[1, .1, 0], [0, 1, 0], [0, 0, 1]],
                        [[float("nan"), 0, 0], [0, 1, 0], [0, 0, 1]]):
            _, scene, frames = self.fixture()
            scene["frames"][0]["K"] = invalid
            with self.assertRaisesRegex(ValueError, "Invalid pinhole"):
                calibrated_train_frames(scene, frames)
        _, scene, frames = self.fixture()
        scene["frames"][0].pop("K"); scene["frames"][0].pop("K_ref")
        with self.assertRaisesRegex(ValueError, "Missing processed"):
            calibrated_train_frames(scene, frames)

    def test_known_fixed_cannot_silently_replace_or_resume_RGB_baseline(self):
        args = self.args("--colmap-intrinsics", "known-fixed")
        with self.assertRaisesRegex(ValueError, "separate --output"):
            validate_colmap_intrinsics_mode(args)
        args.output = Path("control")
        validate_colmap_intrinsics_mode(args)
        args.resume = True
        with self.assertRaisesRegex(ValueError, "fresh database"):
            validate_colmap_intrinsics_mode(args)
        args.resume = False
        args.method = "vggt"
        with self.assertRaisesRegex(ValueError, "only to COLMAP"):
            validate_colmap_intrinsics_mode(args)

    def test_known_fixed_disables_BA_and_absolute_pose_intrinsic_refinement(self):
        mapping = SimpleNamespace(mapper=SimpleNamespace(abs_pose_refine_focal_length=True,
                                                        abs_pose_refine_extra_params=True))
        configure_intrinsic_refinement(mapping, "known-fixed")
        self.assertFalse(mapping.ba_refine_focal_length)
        self.assertFalse(mapping.ba_refine_principal_point)
        self.assertFalse(mapping.ba_refine_extra_params)
        self.assertFalse(mapping.mapper.abs_pose_refine_focal_length)
        self.assertFalse(mapping.mapper.abs_pose_refine_extra_params)

    def test_real_pycolmap_options_if_available_without_running_a_device(self):
        try:
            import pycolmap
        except ImportError:
            self.skipTest("PyCOLMAP is available in the server experiment environment")
        options = pycolmap.IncrementalPipelineOptions()
        configure_intrinsic_refinement(options, "known-fixed")
        actual = options.todict()
        self.assertFalse(actual["ba_refine_focal_length"])
        self.assertFalse(actual["ba_refine_principal_point"])
        self.assertFalse(actual["ba_refine_extra_params"])
        self.assertFalse(actual["mapper"]["abs_pose_refine_focal_length"])
        self.assertFalse(actual["mapper"]["abs_pose_refine_extra_params"])

    def test_automatic_pair_preserves_defaults_without_opening_database(self):
        args = self.args()
        self.assertIsNone(args.colmap_init_images)
        mapping = SimpleNamespace(init_image_id1=-1, init_image_id2=-1)
        policy = configure_colmap_initial_pair(None, "nonexistent", mapping, args, [])
        self.assertEqual((mapping.init_image_id1, mapping.init_image_id2), (-1, -1))
        self.assertEqual(policy["selection"], "automatic")

    def test_explicit_pair_uses_database_ids_not_filename_numbers_or_order(self):
        frames = [{"name": "000024.png"}, {"name": "000044.png"}]
        args = self.args("--colmap-init-images", "000024.png", "000044.png")
        class DB:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read_all_images(self):
                return [SimpleNamespace(name="000044.png", image_id=7),
                        SimpleNamespace(name="000024.png", image_id=108)]
        api = SimpleNamespace(Database=SimpleNamespace(open=lambda _: DB()))
        mapping = SimpleNamespace(init_image_id1=-1, init_image_id2=-1)
        policy = configure_colmap_initial_pair(api, "matched.db", mapping, args, frames)
        self.assertEqual((mapping.init_image_id1, mapping.init_image_id2), (108, 7))
        self.assertEqual(policy["requested_names"], ["000024.png", "000044.png"])
        self.assertEqual(policy["database_image_ids"], [108, 7])
        self.assertFalse(policy["reference_poses_used"])

    def test_explicit_pair_rejects_heldout_unknown_duplicate_and_other_methods(self):
        frames = [{"name": "000024.png"}, {"name": "000044.png"}]
        for pair in [("000024.png", "000024.png"), ("000024.png", "heldout.png"),
                     ("unknown.png", "000044.png")]:
            args = self.args("--colmap-init-images", *pair)
            with self.assertRaisesRegex(ValueError, "two different training images"):
                validate_colmap_initial_pair(args, frames)
        args = self.args("--colmap-init-images", "000024.png", "000044.png")
        args.method = "omega"
        with self.assertRaisesRegex(ValueError, "only to COLMAP"):
            validate_colmap_initial_pair(args, frames)

    def test_explicit_pair_missing_from_database_fails_before_mapping(self):
        frames = [{"name": "000024.png"}, {"name": "000044.png"}]
        args = self.args("--colmap-init-images", "000024.png", "000044.png")
        class DB:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read_all_images(self):
                return [SimpleNamespace(name="000024.png", image_id=1)]
        api = SimpleNamespace(Database=SimpleNamespace(open=lambda _: DB()))
        with self.assertRaisesRegex(ValueError, "missing from the matched database"):
            configure_colmap_initial_pair(api, "matched.db", SimpleNamespace(), args, frames)


if __name__ == "__main__":
    unittest.main()
