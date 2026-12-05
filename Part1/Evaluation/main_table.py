"""Table 1: initialization methods, test quality, camera errors and runtime."""
from Part1.Evaluation.common import read_csv, table, number, SCENE_LABELS, SCENE_ORDER

def generate(source,output):
    values=read_csv(source/'main_results.csv')
    export([r for r in values if r['stage']=='3000'],output/'table1_initialization')


def export(values,destination,*,caption=None):
    rows=[];groups=[]
    methods=('colmap','vggt','omega','da3')
    labels=dict(zip(methods,('COLMAP','VGGT','VGGT-Omega','DA3')))
    values=sorted(values,key=lambda r:(SCENE_ORDER.index(r['dataset']) if r['dataset'] in SCENE_ORDER else len(SCENE_ORDER),methods.index(r['method'])))
    historical=all(r.get('source_type')=='historical_matched_3k' for r in values)
    normalized=all(r.get('nate_percent') not in (None,'') for r in values)
    pose_key='nate_percent' if normalized else 'ate_rmse'
    for r in values:
        if r['split']!='test':continue
        rows.append([SCENE_LABELS.get(r['dataset'],r['dataset'].removeprefix('mip360-').title()),labels[r['method']],
            number(r['psnr']),number(r['ssim'],4),number(r['lpips'],4),number(r.get(pose_key),4),
            number(r.get('rotation_error_deg')),number(r.get('initialization_seconds'),2),number(r.get('total_seconds'),2)])
        groups.append(r['dataset'])
    hardware={r.get('gpu_name','') for r in values if r.get('gpu_name')}
    default_caption='Historical RTX A6000 runs; comparison at 3,000 steps.' if historical else 'Comparison at 3,000 steps of the fixed 15,000-step training trajectory.'
    if len(hardware)>1:default_caption+='\nCourse: RTX A6000; Counter/Garden: RTX 4090. Compare timings within a scene.'
    table(['Scene','Initializer','PSNR ↑','SSIM ↑','LPIPS ↓','nATE (%) ↓' if normalized else 'ATE ↓','Rotation ↓','Init. (s) ↓','Total (s) ↓'],
          rows,destination,groups=groups,metric_directions={2:True,3:True,4:False,5:False,6:False,7:False,8:False},caption=caption or default_caption)
