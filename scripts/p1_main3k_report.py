#!/usr/bin/env python3
"""Audit the fixed-3k main comparison and redraw its public numeric figures.

CPU only. The twelve main models are the 3k states of the same retained 15k
runs. The reference-intrinsics diagnostic is a separate matched fresh pair.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import p1_budget15_report as base

SCENES, METHODS, METRICS = base.SCENES, base.METHODS, base.METRICS
MODEL_ROOT = 'outputs/part1-runtime15-v1'
INIT_ROOT = 'initialization/part1-runtime15-v1'
DIAG_ROOT = 'outputs/part1-referencek3k-v1/re10k-1'
DIAG_INIT = {'pred-k-pred-pose':'initialization/part1-re10k-v2/re10k-1/vggt',
             'ref-k-pred-pose':'initialization/part1-camera-depth-oracle-v1/re10k-1/ref-k-pred-pose'}
DIAG_BASELINE = {'pred-k-pred-pose':'outputs/part1-re10k-v2/re10k-1/vggt',
                 'ref-k-pred-pose':'outputs/part1-camera-depth-oracle-v1/re10k-1/ref-k-pred-pose'}
CAMERA_FIELDS = ('focal_mean_absolute_relative_error_percent','rotation_mean_deg','nate_percent')


def validate_config(config):
    if (config['iterations'] != 3000 or config['source_iterations'] != 15000
            or config['model_root'] != MODEL_ROOT or config['initialization_root'] != INIT_ROOT
            or config['methods'] != list(METHODS)
            or [r['scene'] for r in config['scenes']] != list(SCENES)):
        raise ValueError('Main comparison requires twelve matching 3k states from the retained15k batch')


def checked_checkpoint(model, step):
    ply=model/f'point_cloud/iteration_{step}/point_cloud.ply'
    metadata=base.read(ply.with_name('metadata.json'))
    if not ply.is_file() or ply.stat().st_size<=0 or metadata['iteration']!=step:
        raise ValueError('Missing or mislabeled checkpoint: '+str(ply))


def checkpoint_time(model, runtime):
    value=base.read(model/'checkpoint_runtime.json')['3000']
    if value['iteration']!=3000 or runtime['checkpoint_timings']['3000']!=value:
        raise ValueError('Checkpoint time differs from the original runtime record')
    gs=base.nonnegative(value,'gs_seconds_at_save')
    save=base.nonnegative(value,'model_save_seconds')
    base.close(value['gs_plus_model_save_seconds'],gs+save,'Checkpoint compute plus save')
    if save<=0 or gs<=0 or gs>=runtime['gs_seconds']:
        raise ValueError('3k checkpoint time must precede the complete15k training time')
    if value.get('time_position') != "Saved model is the validation state before this iteration's optimizer/densification":
        raise ValueError('Unknown checkpoint timing position')
    return gs,save


def check_same_alignment(first, second):
    if first['pose_alignment']!=second['pose_alignment']:
        raise ValueError('Evaluation camera alignment changed between3k and15k')


def load_main(root, config, old_config, scene, method, old_public):
    name=scene['scene']
    expected_model=f'{MODEL_ROOT}/{name}/{method}/repeat_00'
    expected_init=f'{INIT_ROOT}/{name}/{method}/repeat_00'
    if (base.within(root,old_public['source_paths']['model'])!=base.within(root,expected_model)
            or base.within(root,old_public['source_paths']['initialization'])!=base.within(root,expected_init)
            or base.within(root,old_public['source_paths']['manifest'])!=base.within(root,scene['manifest'])):
        raise ValueError('Main3k cannot mix independent dense-early and original15k sources')
    old_scene=next(s for s in old_config['scenes'] if s['scene']==name)
    if old_scene['manifest']!=scene['manifest']:
        raise ValueError('Source data split differs')
    old,validation=base.load_main(root,old_config,old_scene,method)
    for key in ('initialization_seconds','gs_seconds','final_save_seconds','total_seconds',
                *CAMERA_FIELDS,*('test_'+m for m in METRICS)):
        base.close(old[key],old_public[key],'Retained15k public value '+key)
    model=base.within(root,expected_model); init=base.within(root,expected_init)
    manifest=base.read(base.within(root,scene['manifest']))
    protocol=base.read(model/'training_protocol.json')
    if protocol.get('initialization_context') is not None:
        raise ValueError('Main comparison must use default predicted cameras')
    if protocol['points_sha256']!=base.digest(init/'points.ply'):
        raise ValueError('Actual main initialization points changed')
    checked_checkpoint(model,3000)
    metric_path=model/'evaluation/test_3000/metrics.json'
    metric=base.checked_metrics(metric_path,manifest,method,3000)
    final=base.checked_metrics(model/'evaluation/test_15000/metrics.json',manifest,method,15000)
    check_same_alignment(metric,final)
    gs,save=checkpoint_time(model,base.read(model/'runtime.json'))
    row={'scene':name,'method':method,'iterations':3000,'source_iterations':15000,'seed':42,
         'initialization_seconds':old['initialization_seconds'],'gs_seconds':gs,
         'final_save_seconds':save,'total_seconds':old['initialization_seconds']+gs+save,
         'initial_points':old['initial_points'],'final_gaussians':metric['gaussian_count'],
         'test_view_count':metric['view_count'],'late_gs_seconds':old['gs_seconds'],
         'late_final_save_seconds':old['final_save_seconds'],'late_total_seconds':old['total_seconds'],
         'validation_psnr_3000':next(v['psnr'] for v in validation if v['iteration']==3000),
         'validation_psnr_15000':old['validation_psnr_15000'],
         'source_paths':{'manifest':scene['manifest'],'initialization':expected_init,'model':expected_model,
                         'final_metrics':metric_path.relative_to(root).as_posix(),
                         'late_metrics':(model/'evaluation/test_15000/metrics.json').relative_to(root).as_posix()},
         **{'test_'+m:metric[m] for m in METRICS},
         **{'late_test_'+m:final[m] for m in METRICS},
         **{f:old[f] for f in CAMERA_FIELDS}}
    actual_camera=base.camera_errors(base.read(init/'cameras.json')['cameras'],manifest['frames'],metric['pose_alignment'])
    for key in CAMERA_FIELDS: base.close(row[key],actual_camera[key],'Fixed training cameras '+key)
    return row


def verify_diagnostic_pair(control, reference, *, control_init, context, root):
    if control.get('initialization_context') is not None:
        raise ValueError('Diagnostic control must retain predicted cameras')
    if (context is None or context['kind']!='camera-depth-oracle' or context['variant']!='ref-k-pred-pose'
            or context['reference_usage']!={'training_K':True,'training_pose':False,'heldout_fit_or_optimization':False}
            or context['evaluation_alignment_policy']!='normal_train_fit'
            or context['cameras_extent_policy']!='normal'
            or base.within(root,context['baseline_initialization'])!=control_init
            or base.within(root,context['baseline_model'])!=base.within(root,DIAG_BASELINE['pred-k-pred-pose'])):
        raise ValueError('Reference-K diagnostic must retain its coherent original matched initialization')
    if reference.get('initialization_context')!=context:
        raise ValueError('Diagnostic training context changed')
    for key in ('optimization','pipeline','seed','validation_iterations'):
        if control[key]!=reference[key]:
            raise ValueError('Diagnostic pair uses different training recipes: '+key)
    ignored={'source_path','model_path'}
    if ({k:v for k,v in control['model'].items() if k not in ignored}
            !={k:v for k,v in reference['model'].items() if k not in ignored}):
        raise ValueError('Diagnostic pair model settings differ')
    if control['validation_iterations']!=[1000,3000]:
        raise ValueError('Diagnostic checkpoint schedule differs')


def load_diagnostic(root):
    from p1_train_support import initialization_context, read_protocol
    manifest_path=base.within(root,'data/part1-re10k-v2/re10k-1/scene.json')
    rows=[]; protocols=[]; contexts=[]; budget_records=[]
    for condition,display in (('pred-k-pred-pose','vggt'),('ref-k-pred-pose','reference_k')):
        init=base.within(root,DIAG_INIT[condition]); model=base.within(root,f'{DIAG_ROOT}/{condition}')
        manifest,protocol,status=base.verify_protocol(root,manifest_path,init,model,expected_iterations=3000,
            baseline=base.within(root,DIAG_BASELINE[condition]+'/training_protocol.json'))
        budget_records.append(checked_diagnostic_record(root, model, condition))
        if protocol['points_sha256']!=base.digest(init/'points.ply'):
            raise ValueError('Diagnostic initialized points changed')
        context=initialization_context(init,manifest_path,project_root=root)
        if context!=protocol.get('initialization_context'):
            raise ValueError('Diagnostic context differs from saved training context')
        _,_,_,alignment,_=read_protocol(manifest_path,init,project_root=root)
        checked_checkpoint(model,3000)
        path=model/'evaluation/test_3000/metrics.json'
        method=base.read(init/'cameras.json')['method']
        metric=base.checked_metrics(path,manifest,method,3000)
        if metric['pose_alignment']!=alignment:
            raise ValueError('Diagnostic evaluation alignment differs from its own training cameras')
        if metric.get('initialization_context')!=context:
            raise ValueError('Diagnostic evaluation context differs')
        if condition=='ref-k-pred-pose':
            train=[f for f in manifest['frames'] if f['split']=='train']
            cameras=base.read(init/'cameras.json')['cameras']
            if [c['name'] for c in cameras]!=[f['name'] for f in train] or any(c['K']!=f['K_ref'] for c,f in zip(cameras,train)):
                raise ValueError('Reference-K inputs do not use exact training reference intrinsics')
        rows.append({'scene':'re10k-1','method':display,'condition':condition,'iterations':3000,'seed':42,
                     'initial_points':status['num_initial_points'],'final_gaussians':metric['gaussian_count'],
                     'test_view_count':metric['view_count'],**{'test_'+m:metric[m] for m in METRICS},
                     'source_paths':{'manifest':manifest_path.relative_to(root).as_posix(),
                                     'initialization':DIAG_INIT[condition],'model':model.relative_to(root).as_posix(),
                                     'final_metrics':path.relative_to(root).as_posix()}})
        protocols.append(protocol);contexts.append(context)
    verify_diagnostic_pair(*protocols,control_init=base.within(root,DIAG_INIT['pred-k-pred-pose']),
                           context=contexts[1],root=root)
    for key in ('original_pair','source_sha256','config_sha256','upstream_commit'):
        if budget_records[0][key]!=budget_records[1][key]:
            raise ValueError('Diagnostic provenance differs between arms: '+key)
    return rows


def checked_diagnostic_record(root,model,condition):
    record=base.read(model/'paired_budget_protocol.json')
    if (record['status']!='complete' or record['condition']!=condition or record['iterations']!=3000
            or record['validation_iterations']!=[1000,3000] or record['seed']!=42):
        raise ValueError('Incomplete or mismatched diagnostic provenance')
    if record['training_protocol_sha256']!=base.digest(model/'training_protocol.json'):
        raise ValueError('Diagnostic training protocol changed after completion')
    if record['allowed_changes']!=['optimization.iterations','resolved_training_configuration.iterations',
                                   'resolved_training_configuration.validation_iterations']:
        raise ValueError('Diagnostic allowed unexpected recipe changes')
    for arm in DIAG_INIT:
        original=base.within(root,DIAG_BASELINE[arm]+'/training_protocol.json')
        protocol=base.read(original); hashes=record['original_pair'][arm]
        if hashes!={'original_protocol_sha256':base.digest(original),
                     **{key:protocol[key] for key in ('manifest_sha256','cameras_sha256','points_sha256')}}:
            raise ValueError('Diagnostic original paired input provenance changed')
    sources={'adapter':'scripts/p1_referencek3k_train.py','trainer':'scripts/p1_train.py',
             'train_support':'scripts/p1_train_support.py','upstream_train':'external/gaussian-splatting/train.py'}
    if record['source_sha256']!={key:base.digest(base.within(root,path)) for key,path in sources.items()}:
        raise ValueError('Diagnostic source provenance changed')
    if record['config_sha256']!=base.digest(base.within(root,'configs/part1-referencek3k-v1.json')):
        raise ValueError('Diagnostic configuration changed')
    return record


def comparisons(rows):
    result=[]
    for r in rows:
        row={'scene':r['scene'],'method':r['method'],
             'training_time_ratio_15k_over_3k':r['late_gs_seconds']/r['gs_seconds'],
             'gs_seconds_3k':r['gs_seconds'],'gs_seconds_15k':r['late_gs_seconds']}
        for metric in METRICS:
            a,b=r['test_'+metric],r['late_test_'+metric]
            row.update({metric+'_3k':a,metric+'_15k':b,metric+'_15k_minus_3k':b-a})
        row['lpips_relative_reduction_15k_percent']=100*(r['test_lpips_vgg']-r['late_test_lpips_vgg'])/r['test_lpips_vgg']
        result.append(row)
    return result


def validate_public(bundle):
    if bundle['iterations']!=3000 or bundle['source_iterations']!=15000:
        raise ValueError('Wrong public main budget')
    if [(r['scene'],r['method']) for r in bundle['runs']]!=[(s,m) for s in SCENES for m in METHODS]:
        raise ValueError('Main3k must contain all twelve fixed-budget results')
    for r in bundle['runs']:
        if r['iterations']!=3000 or r['source_paths']['model']!=f"{MODEL_ROOT}/{r['scene']}/{r['method']}/repeat_00":
            raise ValueError('Main3k cannot mix independent dense-early and original15k sources')
        for name in ('initialization_seconds','gs_seconds','final_save_seconds','late_gs_seconds',
                     *('test_'+m for m in METRICS),*('late_test_'+m for m in METRICS)):
            base.nonnegative(r,name)
        base.close(r['total_seconds'],sum(r[k] for k in ('initialization_seconds','gs_seconds','final_save_seconds')),'Public3k total')
    diagnostic=bundle['k_diagnostic']
    if len(diagnostic)!=2 or [r['condition'] for r in diagnostic]!=['pred-k-pred-pose','ref-k-pred-pose']:
        raise ValueError('Expected the two matched reference-K conditions')
    for r in diagnostic:
        if r['iterations']!=3000 or r['source_paths']['model']!=f"{DIAG_ROOT}/{r['condition']}":
            raise ValueError('Diagnostic must use its matched fresh3k pair')
        for m in METRICS: base.nonnegative(r,'test_'+m)
    if 'comparison' in bundle and bundle['comparison']!=comparisons(bundle['runs']):
        raise ValueError('Budget comparison does not match the fixed-budget scores')


def collect(root, config_path='configs/part1-main3k-v1.json', late_public='outputs/part1-budget15-report/public_data.json'):
    root=Path(root).resolve();config=base.read(base.within(root,config_path));validate_config(config)
    old_config=base.read(base.within(root,'configs/part1-budget15-v1.json'))
    if old_config['model_root']!=MODEL_ROOT or old_config['initialization_root']!=INIT_ROOT:
        raise ValueError('Unexpected source15k configuration')
    old=base.read(base.within(root,late_public)); old_index={(r['scene'],r['method']):r for r in old['runs']}
    rows=[load_main(root,config,old_config,s,m,old_index[(s['scene'],m)]) for s in config['scenes'] for m in METHODS]
    bundle={'schema_version':1,'iterations':3000,'source_iterations':15000,'runs':rows,
            'k_diagnostic':load_diagnostic(root),'comparison':comparisons(rows),'visual_selections':[],
            'mip360_supplement':copy.deepcopy(old.get('mip360',[])),
            'policy':{'main':'All twelve fixed3k models are checkpoints of the same completed15k source runs; no per-method checkpoint selection.',
                      'timing':'Measured initialization plus checkpoint3000 cumulative clean computation and that checkpoint export. Time is read from checkpoint_runtime, not estimated from the15k wall time and not newly timed standalone3k training.',
                      'exclusions':'Validation, other checkpoint saves, diagnostics/logs, final tests and GPU waiting are excluded from main time.',
                      'extension':'Matched3k and15k tests come from the same training trajectory for every one of twelve pairs.',
                      'dense_early':'The separate dense-early runs remain a convergence diagnostic; their tests are not mixed into the main table.',
                      'diagnostic':'Two matched fresh3k runs reuse the original predicted-K/reference-K initializations. Reference K was applied before step zero to backproject predicted depth; normal per-arm train-camera alignment is preserved.',
                      'mip360':'Existing15k quality supplement only; not part of the three-scene3k timing comparison.',
                      'visuals':'Same first/middle/last test views and identical center crop for all methods. Upper rows show full views; yellow boxes identify the details enlarged below. Scores are from full images; image labels are per-view, tables are test means.'}}
    validate_public(bundle)
    bundle['counts']={'main_runs':12,'reference_k_runs':2,
        'fixed3k_better_than_15k':{m:sum((r['test_'+m]<r['late_test_'+m] if m=='lpips_vgg' else r['test_'+m]>r['late_test_'+m]) for r in rows) for m in METRICS}}
    return bundle


def charts(bundle,out):
    validate_public(bundle);out.mkdir(parents=True,exist_ok=True)
    plt=base.plot_setup();np=base.np;x=np.arange(4)
    base.metric_grid(plt,bundle['runs'],SCENES,out/'quality_3k.png','Fixed 3k | test-view reconstruction quality')
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for j,scene in enumerate(SCENES):
        rows=[r for r in bundle['runs'] if r['scene']==scene]
        values=[r['initialization_seconds'] for r in rows]
        axes[0,j].bar(x,values,color=[base.COLORS[m] for m in METHODS])
        for i,v in enumerate(values):axes[0,j].text(i,v,f'{v:.2f}',ha='center',va='bottom',fontsize=9)
        axes[0,j].set_title(base.SCENE_LABELS[scene]+' | initialization');axes[0,j].set_ylabel('Seconds');axes[0,j].margins(y=.20)
        bottom=np.zeros(4)
        for field,label,color in [('initialization_seconds','Initialization','#D6A24A'),('gs_seconds','To 3k model','#4A7BA7'),('final_save_seconds','3k model save','#90B6A4')]:
            values=np.asarray([r[field] for r in rows])/60
            axes[1,j].bar(x,values,bottom=bottom,label=label,color=color);bottom+=values
        for i,v in enumerate(bottom):axes[1,j].text(i,v,f'{v:.2f}',ha='center',va='bottom',fontsize=9)
        axes[1,j].set_title(base.SCENE_LABELS[scene]+' | saved 3k reconstruction');axes[1,j].set_ylabel('Minutes');axes[1,j].margins(y=.20)
        for ax in axes[:,j]:ax.set_xticks(x,[base.LABELS[m] for m in METHODS],rotation=18);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    handles,labels=axes[1,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.944),ncol=3,fontsize=9,frameon=False)
    base.finish(plt,fig,out/'runtime_3k.png','Time to the displayed 3k model',
                'Recorded initialization + cumulative 3k computation + its export; validation and other saves excluded.')
    fig,axes=plt.subplots(3,3,figsize=(13,10))
    for i,scene in enumerate(SCENES):
        rows=[r for r in bundle['runs'] if r['scene']==scene]
        for ax,field,label in zip(axes[i],CAMERA_FIELDS,('Focal error (%)','Rotation error (deg)','Camera-center error (%)')):
            values=[r[field] for r in rows];ax.bar(x,values,color=[base.COLORS[m] for m in METHODS]);ax.margins(y=.20)
            ax.set_title(base.SCENE_LABELS[scene]+' | '+label,fontsize=10);ax.set_xticks(x,[base.LABELS[m] for m in METHODS],rotation=18)
            for k,v in enumerate(values):ax.text(k,v,f'{v:.2f}',ha='center',va='bottom',fontsize=8)
    base.finish(plt,fig,out/'camera_errors.png','Camera accuracy | the initialization used by the 3k comparison',
                'Training cameras remain fixed. One train-camera alignment; center error is relative to reference-trajectory size.')
    rows=bundle['comparison'];y=np.arange(len(rows))
    fig,axes=plt.subplots(1,4,figsize=(17,7.3),sharey=True)
    for ax,m,label in zip(axes[:3],METRICS,('PSNR (dB)','SSIM','LPIPS-VGG')):
        gain=[(-1 if m=='lpips_vgg' else 1)*r[m+'_15k_minus_3k'] for r in rows]
        ax.barh(y,gain,color=['#27846C' if v>=0 else '#B95D43' for v in gain])
        ax.axvline(0,color='#64748B',lw=.8);ax.set_title(label);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        ax.set_xlabel('3k − 15k' if m=='lpips_vgg' else '15k − 3k')
    axes[0].set_yticks(y,[base.SCENE_LABELS[r['scene']]+' / '+base.LABELS[r['method']] for r in rows]);axes[0].invert_yaxis()
    ratio=[r['training_time_ratio_15k_over_3k'] for r in rows]
    axes[3].barh(y,ratio,color='#4A7BA7');axes[3].set_title('Training time');axes[3].set_xlabel('15k / 3k');axes[3].margins(x=.22)
    for k,v in enumerate(ratio):axes[3].text(v+.08,k,f'{v:.1f}×',va='center',fontsize=8)
    axes[3].grid(axis='x',alpha=.2);axes[3].set_axisbelow(True)
    fig.suptitle('Continuing from 3k to 15k | quality gains and extra training time',fontsize=15,fontweight='bold')
    fig.text(.5,.92,'Metric panels: positive / green = 15k better; negative / orange = 3k better.',ha='center',fontsize=10)
    fig.text(.5,.015,'Twelve paired checkpoints from the same runs. Time ratio includes training computation only, excluding initialization and saves.',ha='center',fontsize=9,color='#475569')
    fig.tight_layout(rect=(0,.055,1,.89),w_pad=1.8);fig.savefig(out/'budget_extension.png',dpi=160,facecolor='white');plt.close(fig)


def publish(root,bundle,out):
    out.mkdir(parents=True,exist_ok=True);charts(bundle,out)
    for scene in SCENES:
        rows=[r for r in bundle['runs'] if r['scene']==scene]
        selection=base.render_plate(root,rows,out/'renders'/f'{scene}.png',
            title=base.SCENE_LABELS[scene]+' | 3k test views and matching detail crops')
        bundle['visual_selections'].append({'scene':scene,'test_views':selection})
    bundle['diagnostic_visual_selection']=base.render_plate(root,bundle['k_diagnostic'],out/'reference_k_3k.png',views=1,
        title='Re10k | predicted intrinsics versus reference intrinsics at 3k')
    fields=['scene','method','iterations','initialization_seconds','gs_seconds','final_save_seconds','total_seconds',
            *('test_'+m for m in METRICS),*CAMERA_FIELDS,'late_gs_seconds','late_total_seconds',*('late_test_'+m for m in METRICS)]
    base.write_csv(out/'main_summary.csv',bundle['runs'],fields)
    base.write_csv(out/'comparison_3k_15k.csv',bundle['comparison'],list(bundle['comparison'][0]))
    base.write_csv(out/'reference_k_summary.csv',bundle['k_diagnostic'],['scene','method','condition','iterations',*('test_'+m for m in METRICS)])
    base.write_json(out/'public_data.json',bundle)
    base.write_json(out/'report_files.json',[{'path':p.relative_to(out).as_posix(),'bytes':p.stat().st_size,'sha256':base.digest(p)}
        for p in sorted(out.rglob('*')) if p.is_file() and p.name!='report_files.json'])
    print({'status':'complete','main_runs':12,'diagnostic_runs':2,'counts':bundle['counts'],'output':str(out)})


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--config',default='configs/part1-main3k-v1.json')
    parser.add_argument('--late-public',default='outputs/part1-budget15-report/public_data.json')
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--redraw-public-data',type=Path)
    args=parser.parse_args(argv)
    if args.redraw_public_data:
        charts(base.read(args.redraw_public_data),args.output_root.resolve());return
    root=args.source_root.resolve()
    publish(root,collect(root,args.config,args.late_public),args.output_root.resolve())


if __name__=='__main__':main()
