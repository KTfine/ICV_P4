"""CPU checks for timing boundaries and frozen initializer configuration."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import p1_runtime_initialize as runtime


class FakeClock:
    def __init__(self):
        self.value = 0.
        self.sync_count = 0

    def __call__(self):
        return self.value

    def sync(self):
        self.sync_count += 1


def fixture():
    frames, cameras = [], []
    for i in range(3):
        frame = {"name": f"{i:06d}.png", "width": 256, "height": 256}
        pose = np.eye(4)
        pose[0, 3] = i
        camera = {**frame, "K": [[180., 0., 127.5], [0., 180., 127.5], [0., 0., 1.]], "c2w": pose.tolist()}
        frames.append(frame)
        cameras.append(camera)
    xyz = np.array([[0., 0., 2.], [1., 0., 3.], [2., 1., 4.]], dtype=np.float32)
    rgb = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], dtype=np.uint8)
    return frames, cameras, xyz, rgb


class RuntimeInitializerTests(unittest.TestCase):
    def args(self, method="vggt", extra=()):
        return runtime.parse_args(["--scene", "data/scene.json", "--method", method,
                                   "--output", "initialization/part1-runtime-v1/out", *extra])

    def test_clock_excludes_only_outer_diagnostic_region_and_final_sync(self):
        clock = FakeClock()
        timer = runtime.InitTimer(clock.sync, clock)
        timer.start()
        clock.value = 4.
        with timer.excluded("outer"):
            clock.value = 7.
            with timer.excluded("inner"):
                clock.value = 9.
            clock.value = 11.
        clock.value = 16.
        value = timer.finish()
        self.assertEqual(value["init_seconds"], 9.)
        self.assertEqual(value["excluded_diagnostic_seconds"], 7.)
        self.assertEqual(value["initialization_wall_seconds"], 16.)
        self.assertEqual(value["excluded_breakdown_seconds"], {"outer": 7.})
        self.assertEqual(value["accounting_residual_seconds"], 0.)
        self.assertEqual(clock.sync_count, 4)
        with self.assertRaises(RuntimeError):
            timer.finish()

    def test_exclusion_accounts_exception_without_swallowing_it(self):
        clock = FakeClock()
        timer = runtime.InitTimer(clock.sync, clock)
        timer.start()
        with self.assertRaisesRegex(ValueError, "diagnostic failed"):
            with timer.excluded("audit"):
                clock.value = 3.
                raise ValueError("diagnostic failed")
        clock.value = 5.
        self.assertEqual(timer.finish()["init_seconds"], 2.)

    def test_frozen_config_rejects_budget_and_seed_drift(self):
        for arguments in (["--seed", "43"], ["--max-points", "90000"], ["--confidence-drop", "0.1"]):
            with self.assertRaises(ValueError):
                self.args(extra=arguments)
        args = self.args()
        self.assertEqual(args.vggt_reference, "first")
        self.assertFalse(args.vggt_deduplicate_exact_rgb)
        self.assertFalse(args.resume)
        self.assertEqual(args.colmap_intrinsics, "estimate")

    def test_scene_pairing_and_da3_strategy_must_match_formal_protocol(self):
        args = self.args("colmap", ["--quadratic-overlap", "--loop-endpoints", "10"])
        runtime.validate_scene_policy(args, "dl3dv-2")
        with self.assertRaises(ValueError):
            runtime.validate_scene_policy(args, "re10k-1")
        args = self.args("colmap", ["--colmap-matching", "exhaustive"])
        runtime.validate_scene_policy(args, "mip360-counter")
        with self.assertRaises(ValueError):
            runtime.validate_scene_policy(args, "waymo-405841")
        args = self.args("da3")
        runtime.validate_scene_policy(args, "mip360-stump")
        self.assertEqual(args.da3_ref_view_strategy, "saddle_balanced")
        with self.assertRaises(ValueError):
            runtime.validate_scene_policy(args, "re10k-1")

    def test_geometry_gate_rejects_missing_reordered_or_invalid_output(self):
        frames, cameras, xyz, rgb = fixture()
        runtime.verify_geometry(cameras, xyz, rgb, frames, 100000)
        for wrong in (cameras[:-1], cameras[::-1]):
            with self.assertRaises(ValueError):
                runtime.verify_geometry(wrong, xyz, rgb, frames, 100000)
        wrong = xyz.copy()
        wrong[0, 0] = np.nan
        with self.assertRaises(ValueError):
            runtime.verify_geometry(cameras, wrong, rgb, frames, 100000)
        with self.assertRaises(ValueError):
            runtime.verify_geometry(cameras, xyz, rgb.astype(float), frames, 100000)

    def test_hooks_do_not_change_diagnostic_result_and_restore_functions(self):
        clock = FakeClock()
        timer = runtime.InitTimer(clock.sync, clock)
        def audit():
            clock.value += 2.
            return {"status": "passed", "metric": 7}
        original = runtime.base.save_json
        with patch.object(runtime.base, "audit_network_export", audit):
            timer.start()
            clock.value += 3.
            with runtime.baseline_hooks(timer, {}):
                result = runtime.base.audit_network_export()
            clock.value += 4.
            self.assertEqual(result, {"status": "passed", "metric": 7})
            self.assertEqual(timer.finish()["init_seconds"], 7.)
        self.assertIs(runtime.base.save_json, original)

    def test_da3_path_includes_model_load_and_uses_exact_ray_settings(self):
        calls = {}
        frames, cameras, xyz, rgb = fixture()
        prediction = object()
        class Model:
            model_name = "da3-giant"
            input_processor = object()
            def eval(self):
                calls["eval"] = True
                return self
            def to(self, value):
                calls["device"] = value
                return self
            def inference(self, **kwargs):
                calls["inference"] = kwargs
                return prediction
        class Factory:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                calls["load"] = (args, kwargs)
                return Model()
        class Context:
            def __enter__(self):
                pass
            def __exit__(self, *args):
                pass
        torch = SimpleNamespace(set_num_threads=lambda value: None, inference_mode=Context,
            cuda=SimpleNamespace(synchronize=lambda: None, empty_cache=lambda: None))
        for f in frames:
            f["image_path"] = "source/" + f["name"]
        report = {"timing_seconds": {}}
        args = self.args("da3", ["--da3-ref-view-strategy", "middle"])
        with patch.object(runtime.da3, "prediction_to_geometry", return_value=(cameras, xyz, rgb, {"valid": True})) as convert:
            actual = runtime.da3_geometry(args, frames, {"model_class": Factory, "checkpoint": Path("weights")}, torch, report)
        self.assertEqual(calls["load"], (("weights",), {"strict": True}))
        self.assertEqual(calls["device"], "cuda")
        self.assertEqual(calls["inference"], {"image": [f["image_path"] for f in frames], "extrinsics": None,
            "intrinsics": None, "process_res": 504, "process_res_method": "upper_bound_resize",
            "ref_view_strategy": "middle", "use_ray_pose": True, "infer_gs": False, "export_dir": None})
        self.assertIs(actual[1], xyz)
        convert.assert_called_once_with(frames, prediction, max_points=100000, confidence_drop=.2, seed=42)
        self.assertEqual(set(report["timing_seconds"]), {"load_model", "inference", "filter_unproject"})

    def test_full_cpu_stub_exports_compatible_sidecars_and_refuses_overwrite(self):
        frames, cameras, xyz, rgb = fixture()
        cuda = SimpleNamespace(set_device=lambda value: None, device_count=lambda: 1,
            manual_seed_all=lambda value: None, reset_peak_memory_stats=lambda: None,
            get_device_name=lambda value: "FAKE CPU TEST GPU", synchronize=lambda: None)
        torch = SimpleNamespace(Tensor=type("FakeTensor", (), {}), cuda=cuda, set_num_threads=lambda value: None,
            set_num_interop_threads=lambda value: None, manual_seed=lambda value: None, __version__="TEST")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for frame in frames:
                path = root / frame["name"]
                path.write_bytes(b"CPU test image bytes, validation is mocked")
                frame.update(image_path=str(path), split="train")
            manifest = root / "scene.json"
            manifest.write_text(json.dumps({"scene": "re10k-1", "width": 256, "height": 256, "frames": frames}))
            output = root / "initialization/part1-runtime-v1/re10k-1/vggt/repeat_00"
            args = runtime.parse_args(["--root", str(root), "--scene", str(manifest), "--method", "vggt", "--output", str(output)])
            with patch.dict(sys.modules, {"torch": torch}), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-fake"}), \
                 patch.object(runtime, "require_single_gpu_environment"), \
                 patch.object(runtime, "validate_split_content"), \
                 patch.object(runtime.da3, "copy_training_images"), \
                 patch.object(runtime, "preflight_method", return_value={"source": {"commit": "cpu-stub"}}), \
                 patch.object(runtime.base, "network_initialize", return_value=(copy.deepcopy(cameras), xyz.copy(), rgb.copy())):
                result = runtime.run(args)
                with self.assertRaises(FileExistsError):
                    runtime.run(args)
            self.assertEqual(result["status"], "complete")
            self.assertGreater(result["init_seconds"], 0)
            self.assertAlmostEqual(result["init_seconds"] + result["excluded_diagnostic_seconds"], result["initialization_wall_seconds"])
            status = json.loads((output / "status.json").read_text())
            self.assertEqual(status["input_names"], [f["name"] for f in frames])
            self.assertEqual(status["num_initial_points"], 3)
            self.assertEqual(status["timing_seconds"]["total"], result["init_seconds"])
            self.assertTrue((output / "sparse/0/cameras.txt").is_file())
            self.assertEqual(json.loads((output / "cameras.json").read_text())["missing_images"], [])
            for name, checksum in result["output_sha256"].items():
                self.assertEqual(runtime.digest(output / name), checksum)


if __name__ == "__main__":
    unittest.main()
