"""CPU-only checks of 15k scheduling, validation selection and safe resumption."""
from contextlib import nullcontext, redirect_stdout
import copy
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import p1_budget15_batch as batch


class BudgetBatchTests(unittest.TestCase):
    def setUp(self):
        self.config, self.meta = batch.load_config(ROOT)
        self.plan = batch.build_plan(self.config, self.meta, 'cpu-test')

    def test_new_protocol_has_one_init_eight_nodes_and_fifteen_k(self):
        jobs = self.plan['jobs']
        self.assertEqual(len(jobs), 48 + len(self.config.get('reuse_evaluations', [])))
        self.assertEqual([j['stage'] for j in jobs[:4]], ['initialize', 'train', 'evaluate_final', 'evaluate_best'])
        self.assertEqual(sum(j['stage'] == 'initialize' for j in jobs), 12)
        self.assertEqual(sum(j['stage'] == 'train' for j in jobs), 12)
        self.assertEqual(jobs[1]['child_command'][jobs[1]['child_command'].index('--iterations') + 1], '15000')
        self.assertEqual(set(j['scene'] for j in jobs[:48]), set(batch.SCENES))
        self.assertTrue(all(j['stage'] == 'evaluate_reuse' for j in jobs[48:]))

    def test_two_disjoint_shards_cover_all_main_and_reuse_jobs(self):
        a = batch.build_plan(self.config, self.meta, 'two', shard_count=2, shard_index=0, gpu='0')
        b = batch.build_plan(self.config, self.meta, 'two', shard_count=2, shard_index=1, gpu='1')
        self.assertEqual((len(a['jobs']), len(b['jobs'])), ((48 + len(self.config.get('reuse_evaluations', []))) // 2,) * 2)
        self.assertFalse(set(a['pair_indices']) & set(b['pair_indices']))
        self.assertEqual(set(a['pair_indices']) | set(b['pair_indices']), set(range(12 + len(self.config.get('reuse_evaluations', [])))))
        self.assertEqual({j['id'] for j in a['jobs']} | {j['id'] for j in b['jobs']}, {j['id'] for j in self.plan['jobs']})
        self.assertFalse({j['output'] for j in a['jobs']} & {j['output'] for j in b['jobs']})
        with self.assertRaises(ValueError):
            batch.build_plan(self.config, self.meta, 'two', shard_count=2)

    def test_foreground_guard_and_original_method_arguments(self):
        for job in self.plan['jobs']:
            command = job['command']
            self.assertEqual(command[:4], ['bash', '--noprofile', '--norc', 'scripts/run_gpu.sh'])
            self.assertEqual(command[command.index('--') + 1:], job['child_command'])
            self.assertNotIn('&', command)
            self.assertNotIn('nohup', command)
            if job['stage'] == 'initialize' and job['method'] == 'colmap':
                self.assertIn('--quadratic-overlap', command)
                self.assertEqual(command[command.index('--loop-endpoints') + 1], '10' if job['scene'] == 'dl3dv-2' else '0')
            if job['stage'] == 'initialize' and job['method'] == 'da3':
                self.assertEqual(command[command.index('--da3-ref-view-strategy') + 1], 'middle')

    def test_allocator_override_is_limited_to_dl3dv_da3_initialization(self):
        changed = [job for job in self.plan['jobs'] if job['child_command'][0] == 'env']
        self.assertEqual([job['id'] for job in changed], ['dl3dv-2-da3-initialize'])
        child = changed[0]['child_command']
        self.assertEqual(child[:4], ['env', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', 'python', '-u'])
        self.assertIn('--da3-ref-view-strategy', child)
        self.assertEqual(child[child.index('--da3-ref-view-strategy') + 1], 'middle')
        for job in self.plan['jobs']:
            self.assertEqual(job['command'][job['command'].index('--') + 1:], job['child_command'])

    def test_protocol_and_namespace_drift_fail_closed(self):
        for key, value in [('initializer_repetitions', 3), ('iterations', 30000),
                           ('checkpoints', [1000, 15000]), ('model_root', 'outputs/part1-re10k-v2')]:
            config = copy.deepcopy(self.config); config[key] = value
            with self.assertRaises(ValueError):
                batch.validate_config(config)
        with self.assertRaises(ValueError):
            batch.build_plan(self.config, self.meta, '../escape')

    def selection_fixture(self, root, best=3000, tie=False):
        job = copy.deepcopy(self.plan['jobs'][3])
        model = root / job['model']; (model / 'validation').mkdir(parents=True)
        manifest = root / job['manifest']; manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({'frames': [{'split': 'val', 'name': 'v.png'}, {'split': 'test', 'name': 'test.png'}]}))
        candidates = []
        for step in batch.CHECKPOINTS:
            score = 25.0 if step == best or (tie and step == 7000) else 20.0
            row = {'iteration': step, 'split': 'val', 'psnr': score, 'ssim': 0.8, 'gs_seconds': step / 100,
                   'views': [{'name': 'v.png', 'psnr': score, 'ssim': 0.8}]}
            (model / f'validation/iteration_{step}.json').write_text(json.dumps(row))
            candidates.append(row)
        chosen = next(r for r in candidates if r['iteration'] == best)
        (model / 'best_validation.json').write_text(json.dumps({k: chosen[k] for k in ('iteration', 'psnr', 'ssim', 'gs_seconds')}))
        # A tempting test score cannot affect selection: only validation files are read.
        (model / 'evaluation').mkdir()
        (model / 'evaluation/test_scores.json').write_text(json.dumps({'iteration': 15000, 'psnr': 1000.0}))
        return job, model

    def test_selected_checkpoint_uses_validation_and_earliest_tie(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve(); job, model = self.selection_fixture(root, tie=True)
            self.assertEqual(batch.selected_validation(root, job), 3000)
            resolved = batch.resolve_job(root, job)
            self.assertEqual(resolved['selected_iteration'], 3000)
            self.assertTrue(resolved['output'].endswith('/test_3000'))
            self.assertNotIn('BEST', resolved['command'])
            self.assertFalse(resolved['reuse_final'])
            bad = batch.read(model / 'best_validation.json'); bad['iteration'] = 7000
            (model / 'best_validation.json').write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                batch.selected_validation(root, job)

    def test_best_at_final_reuses_the_fixed_final_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve(); job, _ = self.selection_fixture(root, best=15000)
            resolved = batch.resolve_job(root, job)
            self.assertTrue(resolved['reuse_final'])
            self.assertEqual(resolved['selected_iteration'], 15000)
            self.assertEqual(job['child_command'][job['child_command'].index('--iteration') + 1], 'BEST')

    def test_missing_validation_node_or_wrong_view_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve(); job, model = self.selection_fixture(root)
            path = model / 'validation/iteration_5000.json'
            wrong = batch.read(path); wrong['views'][0]['name'] = 'test.png'; path.write_text(json.dumps(wrong))
            with self.assertRaisesRegex(ValueError, 'coverage'):
                batch.selected_validation(root, job)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                batch.selected_validation(root, job)

    def execute_mocks(self, root, runner, *, resume=False, max_pairs=None, selected=3000):
        with patch.object(batch, 'validate_execution_environment'), \
             patch.object(batch, 'coordinator_lock', side_effect=lambda p: nullcontext()), \
             patch.object(batch, 'freeze_inputs', return_value={'input': 'unchanged'}), \
             patch.object(batch, 'verify_frozen'), \
             patch.object(batch, 'selected_validation', return_value=selected), \
             patch.object(batch.shutil, 'disk_usage', return_value=shutil._ntuple_diskusage(100*1024**3, 0, 100*1024**3)), \
             patch.object(batch, 'run_foreground', side_effect=runner) as launch, \
             patch.object(batch, 'validate_result', return_value={'final': 'hash'}), \
             patch.object(batch.time, 'sleep') as sleep, redirect_stdout(io.StringIO()):
            code = batch.execute(self.plan, self.config, root, resume=resume, max_pairs=max_pairs)
        return code, launch.call_count, sleep.call_args_list

    def test_resource_refusal_stops_without_retry_and_without_settling(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            code, calls, sleeps = self.execute_mocks(root, lambda *args: 3)
            self.assertEqual((code, calls, len(sleeps)), (3, 1, 0))
            state = batch.read(root / self.plan['batch_dir'] / 'status.json')
            self.assertEqual(state['status'], 'blocked_resource')
            code, calls, sleeps = self.execute_mocks(root, lambda *args: 0, resume=True, max_pairs=1)
            self.assertEqual((code, calls, len(sleeps)), (0, 4, 4))
            self.assertTrue(all(call.args == (5,) for call in sleeps))
            state = batch.read(root / self.plan['batch_dir'] / 'status.json')
            self.assertEqual(state['status'], 'ready_for_review')
            self.assertEqual(sum(j['status'] == 'complete' for j in state['jobs'].values()), 4)

    def test_final_best_reuse_does_not_launch_an_extra_gpu_job(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            code, calls, sleeps = self.execute_mocks(root, lambda *args: 0, max_pairs=1, selected=15000)
            self.assertEqual((code, calls, len(sleeps)), (0, 3, 3))
            state = batch.read(root / self.plan['batch_dir'] / 'status.json')
            self.assertTrue(state['jobs'][self.plan['jobs'][3]['id']]['reused_final'])
            code, calls, _ = self.execute_mocks(root, lambda *args: 0, resume=True, max_pairs=1)
            self.assertEqual((code, calls), (0, 4))

    def test_child_error_is_not_resource_refusal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            def failed(command, *args):
                (root / command[command.index('--log') + 1]).write_text(json.dumps({'event': 'launch'}) + '\n')
                return 3
            code, calls, sleeps = self.execute_mocks(root, failed)
            self.assertEqual((code, calls, len(sleeps)), (3, 1, 0))
            self.assertEqual(batch.read(root / self.plan['batch_dir'] / 'status.json')['status'], 'failed')
            with self.assertRaisesRegex(ValueError, 'investigation'):
                self.execute_mocks(root, lambda *args: 0, resume=True)

    def test_existing_output_refused_and_dry_run_has_no_mutations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve(); (root / self.plan['jobs'][0]['output']).mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                self.execute_mocks(root, lambda *args: 0)
        with patch.object(batch, 'execute', side_effect=AssertionError('GPU operation')), \
             patch.object(Path, 'mkdir', side_effect=AssertionError('Mutation')), redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(batch.main(['--run-id', 'dry', '--shard-count', '2', '--shard-index', '1', '--gpu', '1', '--dry-run']), 0)
        self.assertEqual(len(json.loads(stream.getvalue())['jobs']), (48 + len(self.config.get('reuse_evaluations', []))) // 2)

    def test_disjoint_runtime_accounting_includes_intermediate_save(self):
        record = {'wall': 10.0, 'gs': 6.0, 'diagnostics': 1.0, 'mid_save': 2.0, 'final_save': 1.0, 'residual': 0.0}
        batch.check_accounting(record, 'wall', ['gs', 'diagnostics', 'mid_save', 'final_save'], 'residual')
        record['mid_save'] = 0.0
        with self.assertRaises(ValueError):
            batch.check_accounting(record, 'wall', ['gs', 'diagnostics', 'mid_save', 'final_save'], 'residual')


if __name__ == '__main__':
    unittest.main()
