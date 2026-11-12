"""CPU-only tests: no reconstruction subprocesses or GPU discovery are executed."""
from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import p1_workflow as workflow


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.config, self.meta = workflow.load_config()

    def plan(self, *arguments):
        args = workflow.parse_args(list(arguments))
        return workflow.build_plan(args, self.config, self.meta)

    def test_initialization_plan_enables_real_flags_and_routes_devices(self):
        plan = self.plan('--mode', 'initialize', '--dry-run')
        self.assertEqual([j['device'] for j in plan['jobs']], ['gpu', 'gpu', 'gpu'])
        colmap = plan['jobs'][0]['child_command']
        self.assertEqual(colmap[:3], ['python', '-u', 'scripts/p1_initialize.py'])
        expected = {'--colmap-device': 'cuda', '--colmap-max-features': '8192', '--seed': '42',
                    '--overlap': '10', '--colmap-camera-model': 'SIMPLE_PINHOLE',
                    '--colmap-max-runtime-seconds': '1800'}
        for key, value in expected.items():
            self.assertEqual(colmap[colmap.index(key) + 1], value)
        self.assertIn('--quadratic-overlap', colmap)
        for job in plan['jobs']:
            self.assertEqual(job['command'][:7],
                ['bash', '--noprofile', '--norc', 'scripts/run_gpu.sh', '--gpu', '0', '--'])
            self.assertEqual(job['command'][7:], job['child_command'])
            self.assertEqual(job['child_command'][job['child_command'].index('--seed') + 1], '42')
            self.assertNotIn('--max-frames', job['command'])

    def test_prepare_and_training_receive_frozen_settings(self):
        prepare = self.plan('--mode', 'prepare', '--dry-run')['jobs']
        self.assertEqual(len(prepare), 1)
        command = prepare[0]['command']
        self.assertEqual(command[command.index('--split-policy') + 1], 'fixed-holdout')
        self.assertEqual(command[command.index('--val-mod10') + 1], '8')
        self.assertEqual(command[command.index('--sparse-stride') + 1], '30')
        self.assertEqual(prepare[0]['device'], 'cpu')
        for job in self.plan('--mode', 'train', '--dry-run')['jobs']:
            command = job['child_command']
            self.assertEqual(command[command.index('--iterations') + 1], '30000')
            self.assertEqual(command[command.index('--seed') + 1], '42')
            self.assertEqual(command[command.index('--expected-protocol') + 1], self.meta['path'])

    def test_evaluation_defaults_to_validation_test_requires_explicit_choice(self):
        for extra, split in [([], 'val'), (['--eval-split', 'test'], 'test')]:
            plan = self.plan('--mode', 'evaluate', '--dry-run', *extra)
            self.assertEqual(plan['evaluation_split'], split)
            for job in plan['jobs']:
                command = job['child_command']
                self.assertEqual(command[command.index('--split') + 1], split)
                self.assertEqual(command[command.index('--iteration') + 1], '30000')

    def test_dry_run_never_touches_data_creates_logs_or_launches_process(self):
        with patch.object(workflow, 'execute_plan', side_effect=AssertionError('execute forbidden')), \
             patch.object(workflow, 'verify_prepared_data', side_effect=AssertionError('data read forbidden')), \
             patch.object(workflow.subprocess, 'Popen', side_effect=AssertionError('child forbidden')), \
             patch.object(Path, 'mkdir', side_effect=AssertionError('write forbidden')), \
             patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': 'GPU-busy'}), redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(workflow.main(['--mode', 'initialize', '--dry-run']), 0)
        plan = json.loads(stream.getvalue())
        self.assertTrue(plan['dry_run'])
        self.assertEqual(plan['config']['sha256'], self.meta['sha256'])

    def test_stale_configuration_and_unsupported_overrides_fail_closed(self):
        for fields, replacement in [(('split', 'val_mod10'), 3),
                (('initialization', 'colmap', 'quadratic_overlap'), False),
                (('initialization', 'colmap', 'device'), 'cpu'),
                (('initialization', 'colmap', 'seed'), 0),
                (('paths', 'data_root'), 'data/part1'), (('training', 'seed'), 0)]:
            config = copy.deepcopy(self.config)
            target = config
            for field in fields[:-1]: target = target[field]
            target[fields[-1]] = replacement
            with self.assertRaises(ValueError): workflow.validate_config(config)
        for arguments in [('--scenes', 'dl3dv-2'), ('--data-root', 'data/part1'),
                          ('--methods', 'colmap', 'colmap'), ('--run-id', '../old')]:
            with self.assertRaises(ValueError):
                self.plan('--mode', 'initialize', '--dry-run', *arguments)
        with self.assertRaises(ValueError): self.plan('--mode', 'train')

    def fixture(self, directory):
        root = Path(directory)
        destination = root / self.meta['path']
        destination.parent.mkdir(parents=True)
        destination.write_bytes((ROOT / self.meta['path']).read_bytes())
        (root / 'scripts').mkdir()
        for name in ('p1_initialize.py', 'p1_prepare.py', 'p1_train.py', 'p1_evaluate.py'):
            (root / 'scripts' / name).write_text('# inert test fixture; never executed\n')
        return root

    def test_gpu_guard_failure_stops_serial_queue_and_records_own_pids(self):
        plan = self.plan('--mode', 'initialize', '--run-id', 'fixture')
        first, second = MagicMock(pid=111), MagicMock(pid=222)
        first.wait.return_value = first.poll.return_value = 0
        second.wait.return_value = second.poll.return_value = 7
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root = self.fixture(tmp)
            with patch.object(workflow, 'verify_prepared_data') as verified, \
                 patch.object(workflow.subprocess, 'Popen', side_effect=[first, second]) as spawn, \
                 patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}), redirect_stdout(io.StringIO()):
                self.assertEqual(workflow.execute_plan(plan, self.config, root=root), 7)
            verified.assert_called_once()
            self.assertEqual(spawn.call_count, 2)
            for call in spawn.call_args_list:
                self.assertEqual(call.kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
                self.assertEqual(call.kwargs['env']['OMP_NUM_THREADS'], '4')
            state = json.loads((root / 'logs/fixture/workflow.json').read_text())
            self.assertEqual(state['status'], 'failed')
            self.assertEqual([j['pid'] for j in state['jobs']], [111, 222])
            self.assertEqual([j['pid_role'] for j in state['jobs']], ['gpu_guard', 'gpu_guard'])
            self.assertEqual(state['paths'], self.config['paths'])
            with patch.object(workflow, 'verify_prepared_data'), patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}):
                with self.assertRaises(FileExistsError): workflow.execute_plan(plan, self.config, root=root)

    def test_wrong_manifest_or_nested_guard_rejected_before_child_or_log_creation(self):
        plan = self.plan('--mode', 'train', '--run-id', 'fixture')
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root = self.fixture(tmp)
            with patch.object(workflow.subprocess, 'Popen') as spawn, \
                 patch.object(workflow, 'verify_prepared_data', side_effect=ValueError('wrong split')), \
                 patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}):
                with self.assertRaisesRegex(ValueError, 'wrong split'):
                    workflow.execute_plan(plan, self.config, root=root)
                spawn.assert_not_called()
                self.assertFalse((root / 'logs').exists())
            with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': 'GPU-selected'}):
                with self.assertRaisesRegex(RuntimeError, 'outside a GPU guard'):
                    workflow.execute_plan(plan, self.config, root=root)

    def test_changed_config_hash_rejected_before_child(self):
        plan = self.plan('--mode', 'prepare', '--run-id', 'fixture')
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root = self.fixture(tmp)
            path = root / self.meta['path']
            path.write_text(path.read_text() + '\n')
            with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}), patch.object(workflow.subprocess, 'Popen') as spawn:
                with self.assertRaisesRegex(ValueError, 'changed after'):
                    workflow.execute_plan(plan, self.config, root=root)
                spawn.assert_not_called()

    def test_real_manifest_preflight_accepts_exclusions_and_rejects_moved_anchor(self):
        from PIL import Image
        from p1_split import assign_splits, image_integrity, split_protocol
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp)
            directory = root / self.config['paths']['data_root'] / 're10k-1'
            images = directory / 'images'
            images.mkdir(parents=True)
            train = [i for i in range(279) if i % 10 not in (5, 8)]
            val = [i for i in range(279) if i % 10 == 8]
            test = [i for i in range(279) if i % 10 == 5]
            excluded = [i for i in train if i % 30 != 0][:38]
            labels = list(range(279))
            for raw, target in zip(excluded, val[:19] + test[:19]):
                labels[raw] = target
            retained = [i for i in train if i not in excluded]
            for a, b in zip(retained[:128:2], retained[1:128:2]):
                labels[b] = labels[a]
            frames = []
            for i, label in enumerate(labels):
                path = images / f'{i:05d}.png'
                Image.new('RGB', (256, 256), (label % 256, label // 256, 99)).save(path)
                frames.append({'frame_id': i, 'name': path.name, 'image_path': str(path), **image_integrity(path)})
            protocol = split_protocol('fixed-holdout', 8, 30)
            frames, _ = assign_splits(frames, protocol)
            manifest = {'scene': 're10k-1', 'frames': frames, 'split_protocol': protocol}
            path = directory / 'scene.json'
            path.write_text(json.dumps(manifest))
            workflow.verify_prepared_data(root, self.config, ['re10k-1'])
            train_frame = next(f for f in frames if f['split'] == 'train')
            val_frame = next(f for f in frames if f['split'] == 'val')
            train_frame['split'], val_frame['split'] = 'val', 'train'
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'anchor'):
                workflow.verify_prepared_data(root, self.config, ['re10k-1'])


if __name__ == '__main__':
    unittest.main()
