"""Check frozen training parameters against simulated upstream defaults on CPU."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from p1_train import validate_expected_training


class TrainingConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.expected = {"training": dict(iterations=30000, seed=42, sh_degree=3, lambda_dssim=.2,
                         densify_from_iter=500, densify_until_iter=15000, densification_interval=100,
                         validation_iterations=[1000, 3000, 7000, 15000, 30000],
                         pose_optimization=False, depth_supervision=False, exposure_optimization=False)}
        self.model = SimpleNamespace(sh_degree=3, resolution=1, depths="", train_test_exp=False)
        self.optimizer = SimpleNamespace(iterations=30000, lambda_dssim=.2, densify_from_iter=500,
                             densify_until_iter=15000, densification_interval=100,
                             depth_l1_weight_init=0., depth_l1_weight_final=0.,
                             exposure_lr_init=0., exposure_lr_final=0.)

    def validate(self, **kwargs):
        options = dict(iterations=30000, seed=42, model=self.model, optimizer=self.optimizer,
                       checkpoints=[1000, 3000, 7000, 15000, 30000])
        options.update(kwargs)
        return validate_expected_training(self.expected, **options)

    def test_current_recipe_matches_and_records_resolved_values(self):
        self.assertEqual(self.validate(), self.expected["training"])

    def test_upstream_default_drift_is_rejected_not_overridden(self):
        for field, changed in (("lambda_dssim", .3), ("densify_from_iter", 1000),
                               ("densify_until_iter", 20000), ("densification_interval", 200)):
            with self.subTest(field=field):
                optimizer = copy.copy(self.optimizer)
                setattr(optimizer, field, changed)
                with self.assertRaisesRegex(ValueError, field):
                    self.validate(optimizer=optimizer)
                self.assertEqual(getattr(optimizer, field), changed)

    def test_wrong_budget_seed_and_validation_schedule_are_rejected(self):
        for options in ({"iterations": 7000}, {"seed": 0}, {"checkpoints": [30000]}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.validate(**options)

    def test_missing_or_unsupported_protocol_and_runtime_features_rejected(self):
        for field in ("sh_degree", "pose_optimization", "depth_supervision", "exposure_optimization"):
            original = copy.deepcopy(self.expected)
            self.expected["training"].pop(field)
            with self.subTest(missing=field), self.assertRaises(ValueError):
                self.validate()
            self.expected = original
        for field in ("pose_optimization", "depth_supervision", "exposure_optimization"):
            self.expected["training"][field] = True
            with self.subTest(enabled=field), self.assertRaises(ValueError):
                self.validate()
            self.expected["training"][field] = False
        self.model.resolution = 2
        with self.assertRaisesRegex(ValueError, "resolution"):
            self.validate()
        self.model.resolution = 1
        self.optimizer.exposure_lr_init = .01
        with self.assertRaisesRegex(ValueError, "exposure_lr_init"):
            self.validate()


if __name__ == "__main__":
    unittest.main()
