"""Final paper arms. Parameters are frozen; no test-driven search is exposed."""
import copy
import os
from pathlib import Path
from Part1.Tools.configs.paths import PRETRAINED, part2_directory
ROOT=Path(__file__).resolve().parents[2]
PART2=ROOT.parent/'Part2'
CACHE=Path(os.environ.get('CV_PROJECT_CACHE',Path.home()/'.cache/cv-project4'))
ASSETS=Path(os.environ.get('CV_PART3_CACHE',CACHE/'part3'))
SCENES=('waymo-405841','dl3dv-2','re10k-1')
EXTRA_SCENES=('mip360-counter','mip360-garden')
ALL_SCENES=SCENES+EXTRA_SCENES
COMPARISON_ARMS=('tuned_i3dgs','real_only','ours','tuned_i3dgs_hibs')
ABLATION_ARMS=('ours','without_had','without_dropout','without_artifixer','generation_base')
FINAL = {'name': 'paper-final',
 'seed': 42,
 'evaluation_split': 'test',
 'num_rounds': 2,
 'view_selection': {'interpolation_fractions': [0.3333333333333333,
                                                0.6666666666666666],
                    'max_views': 16,
                    'min_overlap': 0.1},
 'geometry': {'depth_source': 'DA3-BASE-conditioned-on-training-cameras',
              'resolution': 504,
              'occlusion_depth_tolerance': 0.1},
 'restoration': {'bidirectional': True,
                 'timestep': 199,
                 'window_size': 3,
                 'low_res_only': True,
                 'prompt': 'remove degradation',
                 'precision': 'float32',
                 'versions': 3,
                 'temporal': {'context': 'dense25', 'weight': 0.5}},
 'confidence': {'method': 'BRPO-Eq9-MASt3R-mutual-matches',
                'descriptor_stride': 4,
                'matcher_resolution': 512,
                'epipolar_error_px': 2.0,
                'min_valid_fraction': 0.01,
                'border_px': 3},
 'optimization': {'steps_per_round': 500,
                  'pseudo_weight': 0.2,
                  'lr_scale': 1.0,
                  'freeze_cameras': True,
                  'reset_optimizer_at_R0': True,
                  'pseudo_history': 'replace',
                  'real_only_control': False},
 'saving': {'checkpoints': True,
            'all_test_renders': True,
            'restoration_diagnostics': True},
 'method': {'name': 'had_dropout',
            'confidence_threshold': 0.9,
            'probability': 0.025},
 'arm': 'ours'}

def make_config(arm,scene,split='test',seed=42,source_run=101):
    if arm not in set(COMPARISON_ARMS+ABLATION_ARMS):raise ValueError('Unknown paper arm.')
    c=copy.deepcopy(FINAL)
    c.update(arm=arm,name=arm,scenes=[scene],seed=seed,evaluation_split=split,
             source_run=source_run, target_source_arm=target_source_arm(scene))
    had=arm not in ('without_had','generation_base','real_only','tuned_i3dgs','tuned_i3dgs_hibs')
    dropout=arm not in ('without_dropout','generation_base','tuned_i3dgs','tuned_i3dgs_hibs')
    temporal=arm not in ('without_artifixer','generation_base','real_only','tuned_i3dgs','tuned_i3dgs_hibs')
    c['components']={'had':had,'dropout':dropout,'artifixer':temporal}
    c['method']={'name':'had_dropout' if had and dropout else 'had_fusion' if had else 'gaussian_dropout' if dropout else 'none'}
    if had:c['method']['confidence_threshold']=0.9
    if dropout:c['method']['probability']=0.025
    if not temporal:c['restoration'].pop('temporal',None)
    c['optimization']['supervision_mode']='real_only' if arm=='real_only' else 'restored'
    return validate(c)

def target_source_arm(scene):
    """Preserve the target producer used by the final course/transfer studies."""
    if scene not in ALL_SCENES:
        raise ValueError('Unknown target-selection scene.')
    return 'without_artifixer' if scene in SCENES else 'ours'

def experiment_scenes(config):
    scenes=tuple(config['scenes'])
    if not scenes or not set(scenes)<=set(ALL_SCENES):raise ValueError('Invalid scene list.')
    return scenes

def validate(c):
    scenes=experiment_scenes(c)
    if c['evaluation_split'] not in ('test','validation'):raise ValueError('Invalid evaluation split.')
    if c['evaluation_split']=='validation' and set(scenes)&set(EXTRA_SCENES):
        raise ValueError('Counter and Garden have no validation split.')
    if type(c['seed']) is not int or c['seed']!=42:raise ValueError('The paper seed is fixed to 42.')
    if c['num_rounds']!=2 or not c['optimization']['freeze_cameras']:
        raise ValueError('Two rounds and fixed training poses are required.')
    if c['optimization']['steps_per_round']!=500 or c['optimization']['lr_scale']!=1.0 or c['optimization']['pseudo_weight']!=0.2:
        raise ValueError('The final numerical recipe is frozen.')
    if c['restoration']['versions']!=3 or not c['restoration']['bidirectional']:
        raise ValueError('Use the frozen three-reference generation budget.')
    if c['view_selection'] != {'interpolation_fractions':[1/3,2/3], 'max_views':16, 'min_overlap':0.1}:
        raise ValueError('The target-view rule is frozen.')
    if c['target_source_arm'] != target_source_arm(scenes[0]):
        raise ValueError('The target-source method must match the final experiments.')
    return c
