"""Fresh-clone recipe preparation uses manifests and settings, never old outputs."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import p1_budget15_prepare_recipes as recipes


class RecipePreparationTests(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory).resolve()
        (root / 'configs').mkdir()
        template = json.loads((ROOT / 'configs/part1-budget15-recipe-reference.json').read_text())
        (root / 'configs/template.json').write_text(json.dumps(template))
        scenes = []
        for name in recipes.SCENES:
            manifest = {'scene': name, 'frames': [{'name': 'train.png', 'split': 'train'},
                {'name': 'val.png', 'split': 'val'}, {'name': 'test.png', 'split': 'test'}]}
            path = root / 'data' / name / 'scene.json'; path.parent.mkdir(parents=True)
            path.write_text(json.dumps(manifest))
            scenes.append({'scene': name, 'manifest': path.relative_to(root).as_posix(),
                           'counts': {'train': 1, 'val': 1, 'test': 1}})
        config = {'scenes': scenes, 'methods': list(recipes.METHODS), 'iterations': 15000, 'initializer_repetitions': 1}
        (root / 'configs/config.json').write_text(json.dumps(config))
        return root, config, template

    def prepare(self, root):
        return recipes.prepare(root, 'configs/config.json', 'configs/template.json', 'configs/part1-budget15-reference')

    def test_generates_twelve_explicit_expectations_without_prior_experiments(self):
        with tempfile.TemporaryDirectory() as directory:
            root, config, template = self.fixture(directory)
            result = self.prepare(root)
            self.assertEqual(result['count'], 12)
            self.assertFalse((root / 'outputs').exists())
            self.assertFalse((root / 'initialization').exists())
            record = json.loads((root / result['files'][0]).read_text())
            self.assertEqual(record['kind'], 'recipe-expectation')
            self.assertFalse(record['is_experiment_result'])
            self.assertEqual(record['manifest_sha256'], recipes.sha256(root / config['scenes'][0]['manifest']))
            for field in recipes.TEMPLATE_FIELDS:
                self.assertEqual(record[field], template[field])
            self.assertNotIn('metrics', record)
            self.assertEqual(self.prepare(root), result)

    def test_changed_manifest_does_not_overwrite_bound_expectations(self):
        with tempfile.TemporaryDirectory() as directory:
            root, config, _ = self.fixture(directory)
            result = self.prepare(root)
            first = root / result['files'][0]; original = first.read_bytes()
            path = root / config['scenes'][0]['manifest']; value = json.loads(path.read_text())
            value['new_metadata'] = True; path.write_text(json.dumps(value))
            with self.assertRaises(FileExistsError):
                self.prepare(root)
            self.assertEqual(first.read_bytes(), original)

    def test_all_inputs_are_validated_before_any_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root, config, _ = self.fixture(directory)
            path = root / config['scenes'][-1]['manifest']; value = json.loads(path.read_text())
            value['frames'][0]['split'] = 'test'; path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'counts'):
                self.prepare(root)
            self.assertFalse((root / 'configs/part1-budget15-reference').exists())

    def test_schedule_changes_or_experiment_output_templates_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, template = self.fixture(directory)
            for key, value in [('iterations', 15000), ('position_lr_max_steps', 15000), ('depth_l1_weight_init', 1.0)]:
                changed = copy.deepcopy(template); changed['optimization'][key] = value
                with self.assertRaises(ValueError):
                    recipes.validate_template(changed)
            changed = copy.deepcopy(template); changed['kind'] = 'experiment-result'
            with self.assertRaises(ValueError):
                recipes.validate_template(changed)

    def test_paths_cannot_write_old_results_or_escape_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _, _ = self.fixture(directory)
            for name in ('outputs/part1-re10k-v2', '../outside', 'configs/part1-budget15-reference-elsewhere'):
                with self.assertRaises(ValueError):
                    recipes.prepare(root, 'configs/config.json', 'configs/template.json', name)


if __name__ == '__main__':
    unittest.main()
