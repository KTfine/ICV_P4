"""CPU fixtures for clean-timing boundaries and unchanged training inputs."""
import copy
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import p1_budget15_train as runtime
from p1_budget15_clock import RuntimeClock


class RecipeTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(source_path="new/input", model_path="new/output", resolution=1, sh_degree=3)
        self.optimizer = SimpleNamespace(iterations=15000, opacity_reset_interval=3000,
                                         position_lr_max_steps=30000, densify_until_iter=15000)
        self.pipeline = SimpleNamespace(antialiasing=False)
        self.resolved = {"iterations": 15000, "seed": 42, "validation_iterations": runtime.CHECKPOINTS}
        self.baseline = {"model": {**vars(self.model), "source_path": "old/input", "model_path": "old/output"},
            "optimization": {**vars(self.optimizer), "iterations": 30000}, "pipeline": vars(self.pipeline).copy(),
            "seed": 42, "manifest_sha256": "abc", "resolved_training_configuration": {**self.resolved,
                "iterations": 30000, "validation_iterations": runtime.BASELINE_CHECKPOINTS}, "checkpoint": None,
            "camera_optimization": False, "exposure_optimization": False,
            "validation_iterations": runtime.BASELINE_CHECKPOINTS}

    def validate(self, baseline=None):
        runtime.validate_baseline_recipe(baseline or self.baseline, model=self.model, optimizer=self.optimizer,
            pipeline=self.pipeline, seed=42, resolved=self.resolved, manifest_sha256="abc")

    def test_different_output_paths_are_allowed_but_entire_recipe_is_compared(self):
        self.validate()
        for key in ("model", "optimization", "pipeline"):
            mutated = copy.deepcopy(self.baseline)
            mutated[key]["unexpected_changed_default"] = 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(mutated)

    def test_oracle_resume_seed_and_input_changes_are_rejected(self):
        for key, value in (("checkpoint", "resume.pth"), ("initialization_context", {"kind": "oracle"}),
                           ("seed", 43), ("manifest_sha256", "other")):
            mutated = copy.deepcopy(self.baseline)
            mutated[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(mutated)

    def test_budget_reduction_does_not_rescale_schedule_or_other_optimizer_fields(self):
        self.validate()
        for key, bad in (("iterations", 30000), ("position_lr_max_steps", 15000),
                         ("densify_until_iter", 7500), ("opacity_reset_interval", 1500)):
            original = getattr(self.optimizer, key)
            setattr(self.optimizer, key, bad)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate()
            setattr(self.optimizer, key, original)

    def test_validation_nodes_are_fixed_and_test_selection_is_impossible(self):
        rows = [{"iteration": i, "split": "val", "psnr": 20., "ssim": .8, "gs_seconds": i / 100.}
                for i in runtime.CHECKPOINTS]
        self.assertEqual(runtime.select_best_validation(rows)["iteration"], 1000)
        rows[3]["psnr"] = 21.
        self.assertEqual(runtime.select_best_validation(rows)["iteration"], 7000)
        for altered in (rows[:-1], rows[::-1], [{**r, "split": "test"} for r in rows],
                        [{**r, "psnr": float("nan")} for r in rows]):
            with self.assertRaises(ValueError):
                runtime.select_best_validation(altered)

    def test_output_namespace_accepts_actual_batch_config_and_rejects_old_results(self):
        project = Path(__file__).resolve().parents[1]
        config = json.loads((project / "configs/part1-budget15-v1.json").read_text())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runtime.validate_output_namespace(root / config["model_root"] / "re10k-1/vggt/repeat_00", root)
            for wrong in ("outputs/part1-runtime-v1/re10k-1/vggt", "outputs/part1-re10k-v2/re10k-1/vggt",
                          "outputs/part1-runtime15-v1", "outputs/part1-runtime15-v1-extra/run",
                          "initialization/part1-runtime15-v1/re10k-1/vggt"):
                with self.subTest(path=wrong), self.assertRaises(ValueError):
                    runtime.validate_output_namespace(root / wrong, root)


class SceneTests(unittest.TestCase):
    def test_training_inputs_and_extent_match_standard_adapter_validation_is_lazy(self):
        from p1_train_support import make_scene_class
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            init = root / "init"; init.mkdir()
            (init / "points.ply").write_bytes(b"fixture")
            output = root / "runtime"; output.mkdir()
            frames, predicted = [], {}
            for i, split in enumerate(["train", "train", "train", "val", "test"]):
                matrix = np.eye(4); matrix[0, 3] = i
                frame = {"name": str(i), "split": split, "K": np.eye(3).tolist(), "c2w": matrix.tolist(),
                         "image_sha256": "already-verified"}
                frames.append(frame)
                if split == "train":
                    predicted[str(i)] = {"name": str(i), "K": frame["K"], "c2w": frame["c2w"]}
            alignment = {"scale": 1.0, "rotation": np.eye(3).tolist(), "translation": [0., 0., 0.]}
            prepared = ({"frames": frames}, predicted, frames[:3], alignment, {"registration_rate": 1.0})
            calls = []
            def camera(frame, K, c2w, uid):
                calls.append((frame["name"], frame["split"]))
                return {"name": frame["name"], "uid": uid, "K": np.asarray(K).tolist(), "c2w": np.asarray(c2w).tolist()}
            class Gaussians:
                def __init__(self):
                    self.active_sh_degree = 3
                    self.get_xyz = np.zeros((3, 3))
                    self._exposure = SimpleNamespace(requires_grad_=lambda value: setattr(self, "exposure_grad", value))
                def create_from_pcd(self, points, cameras, extent):
                    self.inputs = (points, copy.deepcopy(cameras), extent)
                def save_ply(self, path):
                    Path(path).write_bytes(b"final-fixture")
            torch = ModuleType("torch")
            torch.cuda = SimpleNamespace(synchronize=lambda: None)
            reader = ModuleType("scene.dataset_readers")
            reader.fetchPly = lambda path: Path(path).read_bytes()
            clock = RuntimeClock(torch.cuda.synchronize)
            checkpoint_timings = {}
            runtime_class = runtime.runtime_scene_class(prepared, init, clock, torch, 15000, checkpoint_timings)
            with patch.dict(sys.modules, {"torch": torch, "scene.dataset_readers": reader}), \
                 patch.object(runtime, "build_camera", camera):
                clock.start()
                random.seed(42)
                gaussians = Gaussians()
                scene = runtime_class(SimpleNamespace(model_path=str(output)), gaussians)
                self.assertEqual(calls, [("0", "train"), ("1", "train"), ("2", "train")])
                self.assertFalse(gaussians.exposure_grad)
                self.assertAlmostEqual(scene.cameras_extent, 1.1)
                with self.assertRaises(ValueError):
                    scene.getTestCameras()
                with clock.region("diagnostics"):
                    val = scene.getTestCameras()
                    self.assertEqual([c["name"] for c in val], ["3"])
                    self.assertIs(scene.getTestCameras(), val)
                self.assertNotIn(("4", "test"), calls)
                with self.assertRaises(ValueError):
                    scene.save(30000)
                scene.save(1000)
                scene.save(15000)
                timing = clock.stop()
                self.assertGreater(timing["final_save_seconds"], 0)
                self.assertGreater(timing["intermediate_save_seconds"], 0)
                self.assertEqual(set(checkpoint_timings), {"1000", "15000"})
                self.assertGreater(checkpoint_timings["1000"]["model_save_seconds"], 0)
                metadata = json.loads((output / "point_cloud/iteration_15000/metadata.json").read_text())
                self.assertEqual(metadata["active_sh_degree"], 3)
                self.assertEqual(metadata["gaussian_count"], 3)
            # Compare actual standard Scene constructor, including its seeded shuffle.
            oldoutput = root / "standard"
            with patch.dict(sys.modules, {"torch": torch, "scene.dataset_readers": reader}), \
                 patch("p1_train_support.project_path", lambda path, *a, **k: Path(path)), \
                 patch("p1_train_support.read_protocol", return_value=prepared), \
                 patch("p1_train_support.initialization_context", return_value=None), \
                 patch("p1_train_support.build_camera", camera):
                random.seed(42)
                standard_gaussians = Gaussians()
                standard_scene = make_scene_class(root / "scene.json", init)(SimpleNamespace(model_path=str(oldoutput)), standard_gaussians)
            self.assertEqual(gaussians.inputs, standard_gaussians.inputs)
            self.assertEqual(scene.cameras_extent, standard_scene.cameras_extent)

    def test_repeated_integrity_hash_is_removed_only_after_preflight(self):
        frame = {"name": "frame", "image_sha256": "hash", "other": 1}
        with patch.object(runtime, "build_camera", return_value="camera") as build:
            self.assertEqual(runtime.verified_camera(frame, "K", "pose", 3), "camera")
            self.assertEqual(build.call_args.args, ({"name": "frame", "other": 1}, "K", "pose", 3))
        self.assertEqual(frame["image_sha256"], "hash")


if __name__ == "__main__":
    unittest.main()
