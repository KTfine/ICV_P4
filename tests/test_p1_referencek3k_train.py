"""CPU checks for the exact budget-only change of the paired K diagnostic."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import p1_referencek3k_train as paired


class PairedRecipeTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT/'configs/part1-referencek3k-v1.json').read_text(encoding='utf-8'))
        model = {'source_path':'original/input', 'model_path':'original/model',
                 'sh_degree':3, 'resolution':1, 'depths':'', 'train_test_exp':False,
                 'white_background':False, 'data_device':'cpu', 'eval':True}
        old = {'optimization':copy.deepcopy(self.config['original_optimization']),
               'pipeline':copy.deepcopy(self.config['pipeline']), 'model':model, 'seed':42,
               'resolved_training_configuration':{**self.config['training'], 'iterations':30000,
                                                  'validation_iterations':paired.OLD_STEPS},
               'validation_iterations':paired.OLD_STEPS, 'manifest_sha256':'same-scene',
               'test_rgb_used_for_training':False, 'exposure_optimization':False,
               'camera_optimization':False, 'checkpoint':None}
        self.protocols = {name:copy.deepcopy(old) for name in paired.CONDITIONS}
        self.context = {'kind':'camera-depth-oracle', 'variant':'ref-k-pred-pose',
            'baseline_initialization':paired.INPUTS[paired.CONDITIONS[0]][0],
            'baseline_model':paired.INPUTS[paired.CONDITIONS[0]][1],
            'cameras_extent_policy':'normal', 'evaluation_alignment_policy':'normal_train_fit',
            'reference_conditioned_depth_prediction':False,
            'reference_usage':{'training_K':True,'training_pose':False,'heldout_fit_or_optimization':False}}
        self.protocols[paired.CONDITIONS[1]]['initialization_context'] = copy.deepcopy(self.context)
        self.kwargs = {'model':SimpleNamespace(**{**model, 'source_path':'matched/input', 'model_path':'fresh/3k'}),
                       'optimizer':SimpleNamespace(**{**old['optimization'],'iterations':3000}),
                       'pipeline':SimpleNamespace(**old['pipeline']), 'seed':42,
                       'resolved':copy.deepcopy(self.config['training'])}

    def test_only_execution_cap_and_observation_nodes_change(self):
        paired.validate_config(self.config)
        paired.validate_original_pair(self.protocols,self.config)
        for condition in paired.CONDITIONS:
            paired.validate_budget_recipe(self.protocols[condition],**self.kwargs)
        for key,bad in (('position_lr_max_steps',3000),('densify_until_iter',3000),
                        ('opacity_reset_interval',600),('iterations',15000),('random_background',True)):
            changed=copy.deepcopy(self.kwargs);setattr(changed['optimizer'],key,bad)
            with self.subTest(option=key),self.assertRaises(ValueError):
                paired.validate_budget_recipe(self.protocols[paired.CONDITIONS[0]],**changed)

    def test_seed_pipeline_model_and_nodes_cannot_drift(self):
        for field,change in (('seed',43),('pipeline',SimpleNamespace(**{**self.config['pipeline'],'antialiasing':True})),
                             ('resolved',{**self.config['training'],'validation_iterations':[3000]})):
            changed=copy.deepcopy(self.kwargs);changed[field]=change
            with self.subTest(field=field),self.assertRaises(ValueError):
                paired.validate_budget_recipe(self.protocols[paired.CONDITIONS[0]],**changed)
        self.kwargs['model'].resolution=2
        with self.assertRaises(ValueError):
            paired.validate_budget_recipe(self.protocols[paired.CONDITIONS[0]],**self.kwargs)

    def test_original_pair_cannot_mix_protocols_or_resumed_models(self):
        for field,change in (('seed',43),('manifest_sha256','other-scene'),('checkpoint','resume.pth'),
                             ('camera_optimization',True),('test_rgb_used_for_training',True)):
            changed=copy.deepcopy(self.protocols);changed[paired.CONDITIONS[1]][field]=change
            with self.subTest(field=field),self.assertRaises(ValueError):
                paired.validate_original_pair(changed,self.config)

    def test_reference_context_is_required_and_preserves_normalization(self):
        paired.validate_arm_context(paired.CONDITIONS[0],None,self.protocols)
        paired.validate_arm_context(paired.CONDITIONS[1],self.context,self.protocols)
        with self.assertRaises(ValueError):
            paired.validate_arm_context(paired.CONDITIONS[1],None,self.protocols)
        # Even a mutually edited sidecar/protocol may not change this question.
        for field,bad in (('variant','ref-k-ref-pose'),('evaluation_alignment_policy','fixed'),
                          ('cameras_extent_policy','fixed'),('reference_conditioned_depth_prediction',True),
                          ('baseline_model','outputs/unrelated-model')):
            context={**self.context,field:bad}; changed=copy.deepcopy(self.protocols)
            changed[paired.CONDITIONS[1]]['initialization_context']=context
            with self.subTest(field=field),self.assertRaises(ValueError):
                paired.validate_arm_context(paired.CONDITIONS[1],context,changed)

    def test_actual_input_hashes_must_match_each_arm(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);init=root/'init';init.mkdir();manifest=root/'manifest.json'
            manifest.write_bytes(b'original scene')
            (init/'cameras.json').write_bytes(b'original cameras')
            (init/'points.ply').write_bytes(b'original points')
            fields={'manifest_sha256':manifest,'cameras_sha256':init/'cameras.json','points_sha256':init/'points.ply'}
            protocol={k:paired.file_hash(v) for k,v in fields.items()}
            paired.validate_input_binding(protocol,manifest=manifest,initialization=init)
            for field,path in fields.items():
                before=path.read_bytes();path.write_bytes(b'changed')
                with self.subTest(field=field),self.assertRaises(ValueError):
                    paired.validate_input_binding(protocol,manifest=manifest,initialization=init)
                path.write_bytes(before)

    def test_config_rejects_extra_conditions_and_different_input_paths(self):
        for mutate in ('condition','input','cap','nodes'):
            changed=copy.deepcopy(self.config)
            if mutate=='condition':changed['arms']['ref-k-ref-pose']=changed['arms'][paired.CONDITIONS[1]]
            if mutate=='input':changed['arms'][paired.CONDITIONS[0]]['initialization']='initialization/other'
            if mutate=='cap':changed['training']['iterations']=15000
            if mutate=='nodes':changed['training']['validation_iterations']=[100,200,3000]
            with self.subTest(mutate=mutate),self.assertRaises(ValueError):
                paired.validate_config(changed)


if __name__=='__main__':
    unittest.main()
