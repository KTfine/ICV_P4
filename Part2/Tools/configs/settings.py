"""Frozen native baseline/tuned recipes and strict public experiment settings."""
import copy
import importlib.util
import sys
from pathlib import Path
UPSTREAM_COMMIT = "cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42"
PRESET_VERSION = "native-paper-v1"
DEFAULT_PARAMETERS = {'num_kpts': 4096,
 'num_prev_keyframes_check': 20,
 'num_keyframes_miniba_bootstrap': 8,
 'num_pts_miniba_bootstrap': 4000,
 'iters_miniba_bootstrap': 150,
 'min_init_matches_count': 200,
 'min_bootstrap_matches_count': 400,
 'min_num_inliers': 50,
 'num_prev_keyframes_miniba_incr': 5,
 'baseline_thresh': 100.0,
 'min_3d_points': 500,
 'num_pts_miniba_incr': 2000,
 'iters_miniba_incr': 40,
 'num_keyframes_localba': 20,
 'iters_localba': 10,
 'num_global_ba_rounds': 0,
 'num_iterations': 100,
 'finetune_epochs': 40,
 'min_displacement_floor_px': 20.0,
 'lr_poses': 1e-05,
 'lr_colour_corr': 0.0,
 'depth_conf_threshold': 0.25,
 'depth_grid_size': 2,
 'localba_fixed_ratio': 0.3,
 'init_proba_scaler': 2.0}
BASELINE_OVERRIDES = {'num_pts_miniba_bootstrap': 2000,
 'iters_miniba_bootstrap': 75,
 'num_iterations': 30,
 'lr_colour_corr': 0.001,
 'depth_grid_size': 4,
 'finetune_epochs': 0,
 'min_displacement_floor_px': 25.0}

def merge_parameters(base, updates):
    unknown = set(updates) - set(base)
    if unknown:
        raise ValueError(f"Unknown numerical parameters: {sorted(unknown)}")
    result = copy.deepcopy(base)
    for key, value in updates.items():
        if type(value) is not type(base[key]):
            raise ValueError(f"Parameter type differs: {key}")
        result[key] = value
    if result['finetune_epochs'] < 0 or result['num_iterations'] <= 0:
        raise ValueError('Optimization budgets must be nonnegative, with a positive incremental budget.')
    return result


def preset_parameters(name):
    if name not in ('baseline', 'tuned'):
        raise ValueError('Choose baseline or tuned.')
    return merge_parameters(DEFAULT_PARAMETERS, BASELINE_OVERRIDES if name == 'baseline' else {})


def experiment_parameters(experiment):
    return preset_parameters(experiment['preset'])


def validate_experiment(value):
    expected = {'preset','datasets','seed','evaluation_split','gpu','execution','saving','plotting'}
    if set(value) != expected:
        raise ValueError(f'Experiment fields must be {sorted(expected)}.')
    experiment_parameters(value)
    from Part2.Tools.data.dataset import experiment_scenes
    experiment_scenes(value['datasets'], value['evaluation_split'])
    if value['seed'] != 42 or type(value['seed']) is not int:
        raise ValueError('The reconstruction seed is fixed to 42.')
    if value['evaluation_split'] not in ('test','validation') or type(value['gpu']) is not int or value['gpu'] < 0:
        raise ValueError('Invalid split or GPU.')
    ex=value['execution']
    if set(ex)!={'mode','source_run','resume','dry_run'} or ex['mode'] not in ('train_evaluate','evaluate_only','plot_only'):
        raise ValueError('Invalid execution settings.')
    if (ex['mode']!='train_evaluate' or ex['resume']) and not ex['source_run']:
        raise ValueError('This mode requires a source run.')
    if ex['resume'] and ex['mode']!='train_evaluate':
        raise ValueError('Only an interrupted reconstruction can resume.')
    for section, keys in [('saving',{'checkpoints','all_rendered_images','diagnostics'}),
                          ('plotting',{'enabled','image_comparison','metric_comparison','compare_with_run'})]:
        if set(value[section])!=keys:raise ValueError(f'Invalid {section} settings.')
    return copy.deepcopy(value)


def resolve_configuration(source, parameters):
    spec=importlib.util.spec_from_file_location('i3dgs_paper_arguments',Path(source)/'args.py')
    api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
    previous=sys.argv;sys.argv=['i3dgs','-s','__TRAIN_RGB_ONLY__','-m','__MODEL_ARTIFACTS__']
    try: values=vars(api.get_args())
    finally: sys.argv=previous
    for key,value in parameters.items():
        if key in ('finetune_epochs','min_displacement_floor_px'):continue
        if key not in values:raise ValueError(f'Unknown official argument: {key}')
        values[key]=value
    epochs=parameters['finetune_epochs']
    values.update(test_hold=-1,test_frequency=-1,eval_poses=False,use_colmap_poses=False,
                  viewer_mode='none',keep_alive=False,shuffle=False,downsampling=1.0,
                  start_at=0,save_every=-1,save_keyframes=False,num_loader_threads=4,
                  save_at_finetune_epoch=[epochs] if epochs else [])
    return {'upstream_commit':UPSTREAM_COMMIT,'upstream':values,
            'adapter':{'adapter_version':'native-paper-v1','input_max_dimension':640,
                'input_resize':'lanczos','waymo_undistortion':True,'heldout_pose_fitting':False,
                'finetune_epochs':epochs,'min_displacement_floor_px':float(parameters['min_displacement_floor_px']),
                'bootstrap_selection':{'strategy':'native'},'gaussian_rng_seed_policy':'experiment-seed',
                'bootstrap_shape_policy':'actual-upstream-selected-camera-count','pose_export':'analytic-rigid-inverse'}}
