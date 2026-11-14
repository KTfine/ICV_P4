"""CPU checks for camera-consistent re-unprojection; no model inference."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p1_camera_depth_oracle as oracle


def fixture():
    cameras, frames = [], []
    for i, center in enumerate(([0., 0., 0.], [1., .2, 0.], [2., -.2, .1])):
        C = np.eye(4)
        C[:3, 3] = center
        K = np.array([[200., 0, 128], [0, 200., 128], [0, 0, 1]])
        cameras.append({"name": str(i), "width": 256, "height": 256, "K": K.tolist(), "c2w": C.tolist()})
        ref = C.copy()
        ref[:3, 3] = 3 * C[:3, 3] + [7, 2, 1]
        frames.append({"name": str(i), "K_ref": (np.diag([.8, .8, 1]) @ K).tolist(), "c2w_ref": ref.tolist()})
    xy = np.tile([[90., 110.], [150., 170.]], (3, 1))
    samples = {"point_ids": np.arange(1, 7), "counts": np.array([2, 2, 2]), "xy_native": xy,
               "depth_camera_z": np.array([4., 5., 5., 6., 6., 7.])}
    return cameras, frames, samples, {"scale": 3., "rotation": np.eye(3).tolist(), "translation": [7., 2., 1.]}


class GeometryTests(unittest.TestCase):
    def test_only_published_variants_and_no_reference_pose_backprojection(self):
        self.assertEqual(oracle.VARIANTS, ("pred-k-pred-pose", "ref-k-pred-pose"))
        cams, frames, samples, alignment = fixture()
        control_cameras, _, _ = oracle.branch_geometry(samples, cams, frames, alignment, oracle.VARIANTS[0])
        expected_cameras, expected_points, _ = oracle.branch_geometry(samples, cams, frames, alignment, oracle.VARIANTS[1])
        for frame in frames:
            frame["c2w_ref"] = object()  # Must never be read by K-only backprojection.
        actual_cameras, actual_points, normalization = oracle.branch_geometry(samples, cams, frames, None, oracle.VARIANTS[1])
        self.assertEqual(actual_cameras, expected_cameras)
        np.testing.assert_array_equal(actual_points, expected_points)
        np.testing.assert_array_equal([c["c2w"] for c in actual_cameras], [c["c2w"] for c in control_cameras])
        self.assertFalse(normalization["uses_reference_poses"])

    def test_reference_K_changes_points_and_preserves_source_projection(self):
        cams, frames, samples, alignment = fixture()
        _, original, _ = oracle.branch_geometry(samples, cams, frames, alignment, oracle.VARIANTS[0])
        cameras, changed, norm = oracle.branch_geometry(samples, cams, frames, alignment, oracle.VARIANTS[1])
        self.assertFalse(np.allclose(changed, original))
        self.assertLess(oracle.source_projection_error(changed, cameras, samples)["max_source_projection_error_pixels"], 1e-10)
        self.assertEqual(norm["target_extent"], 10)

    def test_recovery_rejects_non_grid_source_points(self):
        cams, _, samples, _ = fixture()
        xyz = oracle.unproject_samples(samples, cams)
        preprocessing = {"original_to_network": np.eye(3).tolist(), "network_width": 256, "network_height": 256}
        recovered, _ = oracle.recover_depth_samples(xyz, cams, samples["counts"], preprocessing)
        np.testing.assert_allclose(recovered["depth_camera_z"], samples["depth_camera_z"])
        xyz[0, 0] += .01
        with self.assertRaisesRegex(ValueError, "source pixel recovery"):
            oracle.recover_depth_samples(xyz, cams, samples["counts"], preprocessing)

    def test_import_does_not_overwrite_worker_thread_limits(self):
        import importlib
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}):
            importlib.reload(oracle)
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "2")
            self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "2")


if __name__ == "__main__":
    unittest.main()
