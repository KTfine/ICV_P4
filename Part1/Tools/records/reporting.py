"""Collect completed native Part 1 artifacts into publication CSV records."""
from pathlib import Path
import shutil
from Part1.Tools.records.storage import read_json, merge_csv, write_csv
from Part1.Tools.configs.paths import PROJECT

def collect_part1(plan):
    rows=[];frames=[];curves=[]
    for job in plan['jobs']:
        model=Path(job['model']);initialization=Path(job['initialization'])
        scoring=model/'evaluation'/f"{plan['split']}_{plan['comparison_iteration']}"
        report=read_json(scoring/'metrics.json');training=read_json(model/'training_status.json')
        if training['status']!='complete' or training['iteration']!=plan['training_iterations']:
            raise ValueError('An incomplete reconstruction cannot enter the main table.')
        manifest=read_json(job['manifest'])
        expected=[f['name'] for f in manifest['frames'] if f['split']==plan['split']]
        if [v['name'] for v in report['per_view']]!=expected:raise ValueError('Held-out support changed.')
        initial_runtime=read_json(initialization/'runtime.json')
        init_time=initial_runtime['init_seconds']
        timing=read_json(model/'point_cloud'/f"iteration_{plan['comparison_iteration']}"/'timing.json')
        wall=timing['training_seconds']
        save_seconds=timing['save_seconds']
        alignment=report['pose_alignment']
        protocol=read_json(model/'training_protocol.json')
        base={'dataset':job['scene'],'method':job['method'],'stage':str(plan['comparison_iteration']),
              'split':'validation' if plan['split']=='val' else 'test','seed':42,
              'num_eval_images':len(expected),'source_run':plan['run'],'protocol_id':'part1-fixed-3k-v1'}
        rows.append({**base,'psnr':report['psnr'],'ssim':report['ssim'],'lpips':report['lpips_vgg'],
                     'ate_rmse':alignment['ate_rmse_reference_units'],
                     'nate_percent':100*alignment['ate_rmse_over_reference_rms_radius'],
                     'source_type':'fresh_native_resolution_3k_prefix' if plan['training_iterations']==3000 else 'fresh_native_resolution_15k_trajectory',
                     'gpu_name':protocol['gpu_name'],
                     'gpu_uuid':protocol['gpu_uuid'],
                     'initial_points':initial_runtime['initial_points'],
                     'initialization_memory_policy':initial_runtime.get('device_policy',{}).get('mode','resident_gpu'),
                     **{key:protocol.get(key,'') for key in ('python_version','torch_version','cuda_version')},
                     'rotation_error_deg':alignment['rotation_mean_deg'],
                     'initialization_seconds':init_time,'reconstruction_seconds':wall,'checkpoint_save_seconds':save_seconds,'total_seconds':init_time+wall+save_seconds,
                     'timing_scope':timing['scope']+' Total includes initialization and the comparison checkpoint save.',
                     'num_input_views':report['registration']['requested_training_cameras'],
                     'num_registered_views':report['registration']['registered_training_cameras'],
                     'gaussian_count':report['gaussian_count'],
                     'training_peak_vram_gb':timing['peak_allocated_bytes']/2**30,
                     'evaluation_peak_vram_gb':report['peak_allocated_bytes']/2**30})
        refs={f['name']:f['image_path'] for f in manifest['frames']}
        for v in report['per_view']:
            image_id=Path(v['name']).stem
            target=PROJECT/'Part1/Output/Images'/job['scene']/job['method']/(image_id+'_render.png')
            if plan['split']=='val':target=target.with_name(image_id+'_validation_render.png')
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(scoring/(image_id+'_render.png'),target)
            frames.append({**base,'image_id':image_id,'psnr':v['psnr'],'ssim':v['ssim'],'lpips':v['lpips_vgg'],
                           'render_path':str(target.relative_to(PROJECT)),
                           'reference_path':str(Path(refs[v['name']]).relative_to(PROJECT))})
        for p in sorted((model/'validation').glob('iteration_*.json')):
            v=read_json(p)
            if not v['views']:continue
            curves.append({**base,'split':'validation','iteration':v['iteration'],
                'comparison_iteration':plan['comparison_iteration'],
                'source_type':'fresh_native_resolution_3k_prefix' if plan['training_iterations']==3000 else 'fresh_native_resolution_15k_trajectory',
                'training_seconds':v['wall_excluding_validation_seconds'],'psnr':v['psnr'],'ssim':v['ssim'],
                'gaussian_count':v.get('gaussian_count','')})
    destination=PROJECT/'Part1/Result'
    keys=('dataset','method','stage','split','seed')
    merge_csv(destination/'main_results.csv',rows,keys)
    merge_csv(destination/'per_image_metrics.csv',frames,(*keys,'image_id'))
    if curves:replace_convergence_runs(destination/'convergence.csv',curves)
    return destination


def replace_convergence_runs(path, curves):
    """Replace whole measured trajectories, never splice checkpoints from two runs."""
    import csv
    path = Path(path)
    keys = ('dataset', 'method', 'split', 'seed')
    identity = lambda row: tuple(str(row[k]) for k in keys)
    incoming = {identity(row) for row in curves}
    previous = []
    if path.exists():
        with path.open(newline='') as stream:
            previous = [row for row in csv.DictReader(stream) if identity(row) not in incoming]
    write_csv(path, [*previous, *curves])
