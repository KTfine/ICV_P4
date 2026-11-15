"""CPU checks for reused inputs, shorter budget and RNG-isolated observations."""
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
import p1_early3k_train as runtime
from p1_budget15_clock import RuntimeClock


class RecipeTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(source_path="new/input", model_path="new/output", resolution=1, sh_degree=3)
        self.optimizer = SimpleNamespace(iterations=3000, opacity_reset_interval=3000,
                                         position_lr_max_steps=30000, densify_until_iter=15000)
        self.pipeline = SimpleNamespace(antialiasing=False)
        self.resolved = {"iterations": 3000, "seed": 42, "validation_iterations": runtime.CHECKPOINTS}
        self.baseline = {"model": {**vars(self.model), "source_path": "old/input", "model_path": "old/output"},
            "optimization": {**vars(self.optimizer), "iterations": 15000}, "pipeline": vars(self.pipeline).copy(),
            "seed": 42, "manifest_sha256": "abc", "cameras_sha256": "cameras", "points_sha256": "points",
            "resolved_training_configuration": {**self.resolved,
                "iterations": 15000, "validation_iterations": runtime.BASELINE_CHECKPOINTS}, "checkpoint": None,
            "camera_optimization": False, "exposure_optimization": False,
            "validation_iterations": runtime.BASELINE_CHECKPOINTS}

    def validate(self, baseline=None):
        runtime.validate_baseline_recipe(baseline or self.baseline, model=self.model, optimizer=self.optimizer,
            pipeline=self.pipeline, seed=42, resolved=self.resolved,
            input_hashes={"manifest": "abc", "cameras": "cameras", "points": "points"})

    def test_different_output_paths_are_allowed_but_entire_recipe_is_compared(self):
        self.validate()
        for key in ("model", "optimization", "pipeline"):
            mutated = copy.deepcopy(self.baseline)
            mutated[key]["unexpected_changed_default"] = 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(mutated)

    def test_oracle_resume_seed_and_input_changes_are_rejected(self):
        for key, value in (("checkpoint", "resume.pth"), ("initialization_context", {"kind": "oracle"}),
                           ("seed", 43), ("manifest_sha256", "other"),
                           ("cameras_sha256", "other"), ("points_sha256", "other")):
            mutated = copy.deepcopy(self.baseline)
            mutated[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(mutated)

    def test_budget_reduction_does_not_rescale_schedule_or_other_optimizer_fields(self):
        self.validate()
        for key, bad in (("iterations", 15000), ("position_lr_max_steps", 3000),
                         ("densify_until_iter", 3000), ("opacity_reset_interval", 600)):
            original = getattr(self.optimizer, key)
            setattr(self.optimizer, key, bad)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate()
            setattr(self.optimizer, key, original)

    def test_validation_nodes_are_fixed_and_test_selection_is_impossible(self):
        rows = [{"iteration": i, "split": "val", "psnr": 20., "ssim": .8, "gs_seconds": i / 100.}
                for i in runtime.CHECKPOINTS]
        self.assertEqual(runtime.select_best_validation(rows)["iteration"], 100)
        rows[3]["psnr"] = 21.
        self.assertEqual(runtime.select_best_validation(rows)["iteration"], 400)
        for altered in (rows[:-1], rows[::-1], [{**r, "split": "test"} for r in rows],
                        [{**r, "psnr": float("nan")} for r in rows]):
            with self.assertRaises(ValueError):
                runtime.select_best_validation(altered)

    def test_output_namespace_accepts_actual_batch_config_and_rejects_old_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runtime.validate_output_namespace(root / "outputs/part1-early3k-v1/re10k-1/vggt/repeat_00", root)
            for wrong in ("outputs/part1-runtime-v1/re10k-1/vggt", "outputs/part1-re10k-v2/re10k-1/vggt",
                          "outputs/part1-runtime15-v1/re10k-1/vggt/repeat_00", "outputs/part1-early3k-v1",
                          "outputs/part1-early3k-v1-extra/run", "initialization/part1-early3k-v1/re10k-1/vggt"):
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
            runtime_class = runtime.runtime_scene_class(prepared, init, clock, torch, 3000, checkpoint_timings)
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
                scene.save(100)
                scene.save(3000)
                timing = clock.stop()
                self.assertGreater(timing["final_save_seconds"], 0)
                self.assertGreater(timing["intermediate_save_seconds"], 0)
                self.assertEqual(set(checkpoint_timings), {"100", "3000"})
                self.assertGreater(checkpoint_timings["100"]["model_save_seconds"], 0)
                metadata = json.loads((output / "point_cloud/iteration_3000/metadata.json").read_text())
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


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.python_before = random.getstate()
        self.numpy_before = np.random.get_state()
        self.addCleanup(random.setstate, self.python_before)
        self.addCleanup(np.random.set_state, self.numpy_before)
        self.cpu_rng = random.Random(7)
        self.cuda_rng = random.Random(8)
        self.torch = SimpleNamespace(
            get_rng_state=self.cpu_rng.getstate, set_rng_state=self.cpu_rng.setstate,
            cuda=SimpleNamespace(get_rng_state_all=lambda: [self.cuda_rng.getstate()],
                                 set_rng_state_all=lambda states: self.cuda_rng.setstate(states[0])))

    def draws(self):
        return (random.random(), float(np.random.random()), self.cpu_rng.random(), self.cuda_rng.random())

    def reset(self):
        random.seed(42)
        np.random.seed(42)
        self.cpu_rng.seed(7)
        self.cuda_rng.seed(8)

    def test_more_observations_leave_training_draws_unchanged(self):
        def simulate(observed_steps):
            self.reset()
            sampled = []
            for step in range(1, 3001):
                sampled.append(self.draws())
                if step in observed_steps:
                    with runtime.preserve_training_rng(self.torch):
                        for _ in range(5):
                            self.draws()  # Observation code may consume every RNG.
            return sampled
        sparse = simulate({1000, 3000})
        dense = simulate(set(runtime.CHECKPOINTS))
        self.assertEqual(sparse, dense)

    def test_all_rng_states_restore_if_validation_raises(self):
        self.reset()
        expected_next = self.draws()
        self.reset()
        with self.assertRaisesRegex(RuntimeError, "bad validation"):
            with runtime.preserve_training_rng(self.torch):
                self.draws()
                raise RuntimeError("bad validation")
        self.assertEqual(self.draws(), expected_next)

    def test_user_requested_twenty_nodes_and_old_module_stays_unchanged(self):
        import p1_budget15_train
        self.assertEqual(runtime.CHECKPOINTS,
                         list(range(100, 1001, 100)) + list(range(1200, 3001, 200)))
        self.assertEqual(len(runtime.CHECKPOINTS), 20)
        self.assertEqual(p1_budget15_train.CHECKPOINTS, runtime.BASELINE_CHECKPOINTS)
        args = runtime.parse_args(['--manifest', 'm', '--initialization', 'i', '--output', 'o',
                                   '--expected-protocol', 'e', '--baseline-protocol', 'b'])
        self.assertEqual(args.iterations, 3000)


if __name__ == "__main__":
    unittest.main()
