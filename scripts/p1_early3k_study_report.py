#!/usr/bin/env python3
"""Export the accepted early-training study, or redraw its public numeric charts.

CPU only. --data needs only the published JSON. The stage-image plate is an
existing observed-render artifact copied with --stages during source export.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import zipfile

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '4'

SCENES = ('re10k-1', 'dl3dv-2', 'waymo-405841')
METHODS = ('colmap', 'vggt', 'omega', 'da3')
METRICS = ('psnr', 'ssim', 'lpips_vgg')
STEPS = tuple(range(100, 1001, 100)) + tuple(range(1200, 3001, 200))
LABELS = {'colmap':'COLMAP', 'vggt':'VGGT', 'omega':'VGGT-Omega', 'da3':'DA3'}
SCENE_LABELS = {'re10k-1':'Re10k-1', 'dl3dv-2':'DL3DV-2', 'waymo-405841':'Waymo'}
COLORS = {'colmap':'#2474A6', 'vggt':'#D26936', 'omega':'#27846C', 'da3':'#8760A6'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def identity(row):
    return row['scene'], row['method']


def close(a, b):
    if not math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError(f'Inconsistent recorded values: {a} / {b}')


def metric_values(record, prefix=''):
    result = {m:float(record[prefix+m]) for m in METRICS}
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError('Non-finite metric')
    return result


def build(progress, audit, late):
    if audit['status'] != 'passed' or audit['complete_runs'] != 10 or audit['held_runs'] != 2:
        raise ValueError('Accepted study requires ten audited complete runs and two stopped diagnostics')
    audited = {identity(r):r for r in audit['results']}
    previous = {identity(r):r for r in late['runs']}
    validation = [{k:r[k] for k in ('scene','method','iteration','psnr','ssim','gs_seconds','gaussian_count','checkpoint_saved')}
                  for r in progress['validation']]
    runs = []
    for row in progress['runs']:
        key = identity(row); old = previous[key]
        observed = [v for v in validation if identity(v)==key]
        observed.sort(key=lambda v:v['iteration'])
        if [v['iteration'] for v in observed] != list(STEPS[:len(observed)]):
            raise ValueError('Observed steps are not a prefix of the configured schedule')
        best = max(observed, key=lambda v:(v['psnr'],-v['iteration']))
        item = {'scene':key[0], 'method':key[1], 'status':'complete' if row['status']=='complete' else 'stopped',
                'observed_nodes':len(observed), 'saved_checkpoints':sum(v['checkpoint_saved'] for v in observed),
                'last_observed_iteration':observed[-1]['iteration'], 'best_observed_iteration':best['iteration'],
                'best_observed_validation_psnr':best['psnr'], 'best_observed_gs_seconds':best['gs_seconds'],
                'fixed3k_test':None, 'validation_selected_test':None, 'selected_iteration':None, 'runtime3k':None,
                'fixed15k_test':metric_values(old,'test_'),
                'runtime15k':{k:old[k] for k in ('initialization_seconds','gs_seconds','final_save_seconds','total_seconds')}}
        for m in METRICS:
            close(row['late15k']['test_'+m], item['fixed15k_test'][m])
        if row['status']=='complete':
            record = audited[key]
            checks = ('input_hashes_match_15k_and_actual_files','optimizer_matches_15k_except_execution_cap',
                      'alignment_matches_15k','source_hashes_match_actual_files','timing_accounting_closes',
                      'all_checkpoint_models_and_previews_present','validation_selection_verified','final_and_selected_tests_verified')
            if not all(record.get(k) is True for k in checks):
                raise ValueError('Completed run has an unpassed audit')
            if len(observed)!=20 or not all(v['checkpoint_saved'] for v in observed):
                raise ValueError('Complete run lacks its twenty saved nodes')
            if record['best_val_step']!=best['iteration'] or row['selected_iteration']!=best['iteration']:
                raise ValueError('Selected node differs from validation maximum')
            item['selected_iteration'] = best['iteration']
            for source, target, step in (('test_fixed3k','fixed3k_test',3000),
                                         ('test_validation_selected','validation_selected_test',best['iteration'])):
                if row[source]['status']!='complete' or row[source]['iteration']!=step:
                    raise ValueError('Missing or mislabeled test evaluation')
                values = metric_values(row[source])
                for m in METRICS:
                    close(values[m],record['tests'][str(step)][m])
                item[target] = values
            item['runtime3k'] = {'initialization_seconds':old['initialization_seconds'],
                                 'gs_seconds':record['gs_seconds'], 'final_save_seconds':record['final_save_seconds'],
                                 'total_seconds':old['initialization_seconds']+record['gs_seconds']+record['final_save_seconds']}
        elif row['status']=='held' and key in {('re10k-1','vggt'),('re10k-1','da3')}:
            item['stop_reason'] = 'early_plateau' if key[1]=='vggt' else 'early_validation_decline'
            if row['test_fixed3k']['status']=='complete' or row['selection_status']=='complete':
                raise ValueError('Stopped diagnostic cannot provide a complete-budget test or selection')
        else:
            raise ValueError('Unexpected unfinished or failed group')
        runs.append(item)
    data = {'schema_version':1, 'study':'early_training_diagnostic', 'training_cap':3000,
            'observation_steps':list(STEPS), 'runs':runs, 'validation':validation,
            'stage_views':progress['held_stage_selections'],
            'protocol':{'main_comparison':'Twelve fixed-15k runs; this diagnostic keeps ten completed 3k runs and two early-stopped examples.',
                        'training':'Fresh training from the same initialization, splits, seed and optimization schedule as the 15k study; only the execution cap and observation nodes change.',
                        'stopped_groups':'Re10k VGGT and DA3 stop at their actual observed nodes and illustrate a low early plateau and an early decline. No 3k test result is inferred for them.',
                        'checkpoint_selection':'Validation PSNR chooses a node from the full twenty observations of each completed 3k run; test scores are reported afterwards.',
                        'timing':'3k training and final-save times are newly measured. Initialization time is reused from the fixed-15k study. Total is the sum of these components, excluding validation, intermediate saves, logs, extra checks, test evaluation and GPU waiting.',
                        'repeatability':'The 3k and 15k curves come from separate runs and are not joined as one training trajectory.',
                        'stage_images':'Existing same-view validation renders; labels on the image plate are per-view PSNR, while the curves use validation-set means.'}}
    validate(data)
    data['comparison'] = comparisons(data)
    data['counts'] = counts(data)
    return data


def validate(data):
    if tuple(data['observation_steps']) != STEPS:
        raise ValueError('Unexpected observation schedule')
    keys = [identity(r) for r in data['runs']]
    if len(keys)!=12 or set(keys)!={(s,m) for s in SCENES for m in METHODS}:
        raise ValueError('Expected three scenes and four methods')
    for r in data['runs']:
        rows = sorted((v for v in data['validation'] if identity(v)==identity(r)),key=lambda v:v['iteration'])
        if [v['iteration'] for v in rows]!=list(STEPS[:len(rows)]):
            raise ValueError('Invalid validation sequence')
        if r['status']=='complete':
            if len(rows)!=20 or not all(v['checkpoint_saved'] for v in rows) or r['fixed3k_test'] is None:
                raise ValueError('Complete run missing saved nodes or test')
            best = max(rows,key=lambda v:(v['psnr'],-v['iteration']))
            if r['selected_iteration']!=best['iteration'] or r['validation_selected_test'] is None:
                raise ValueError('Invalid validation selection')
            runtime = r['runtime3k']
            close(runtime['total_seconds'],sum(runtime[k] for k in ('initialization_seconds','gs_seconds','final_save_seconds')))
        elif r['status']=='stopped':
            if any(r[k] is not None for k in ('fixed3k_test','selected_iteration','validation_selected_test','runtime3k')):
                raise ValueError('Stopped run included as complete-budget comparison')
        else:
            raise ValueError('Unexpected public status')
    if sum(r['status']=='complete' for r in data['runs'])!=10:
        raise ValueError('Expected ten completed runs')


def comparisons(data):
    result=[]
    for r in data['runs']:
        if r['status']!='complete':
            continue
        row={'scene':r['scene'],'method':r['method'],'selected_iteration':r['selected_iteration']}
        for metric in METRICS:
            a,b=r['fixed3k_test'][metric],r['fixed15k_test'][metric]
            row.update({f'fixed3k_{metric}':a, f'fixed15k_{metric}':b, f'fixed3k_minus_15k_{metric}':a-b,
                        f'selected_{metric}':r['validation_selected_test'][metric]})
        result.append(row)
    return result


def counts(data):
    comparison=comparisons(data)
    return {'complete':10, 'stopped':2, 'observed_nodes':len(data['validation']),
            'saved_checkpoints':sum(v['checkpoint_saved'] for v in data['validation']),
            'fixed3k_better_than_15k':{m:sum((r['fixed3k_minus_15k_'+m]<0 if m=='lpips_vgg' else r['fixed3k_minus_15k_'+m]>0) for r in comparison) for m in METRICS}}


def plot_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    return plt


def curves(data,out):
    plt=plot_setup()
    for xkey, xlabel, filename in (('iteration','Training steps','validation_steps.png'),
                                   ('gs_seconds','Cumulative 3DGS training time (s)','validation_time.png')):
        fig,axes=plt.subplots(1,3,figsize=(14,4.8))
        for ax,scene in zip(axes,SCENES):
            for method in METHODS:
                run=next(r for r in data['runs'] if identity(r)==(scene,method))
                rows=[v for v in data['validation'] if identity(v)==(scene,method)]
                stopped=run['status']=='stopped'
                ax.plot([r[xkey] for r in rows],[r['psnr'] for r in rows],color=COLORS[method],
                        linestyle='--' if stopped else '-',marker='s' if stopped else 'o',ms=3,
                        label=LABELS[method])
            ax.set_title(SCENE_LABELS[scene],fontweight='bold',pad=12)
            ax.set_xlabel(xlabel); ax.set_ylabel('Validation PSNR (dB)'); ax.grid(alpha=.2)
            if xkey=='iteration':ax.set_xlim(0,3050)
            else:ax.set_xlim(left=0)
        handles,labels=axes[1].get_legend_handles_labels()
        fig.suptitle('How quickly does reconstruction improve?',fontsize=16,fontweight='bold',y=.99)
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.92),ncol=4,frameon=False)
        fig.text(.5,.025,'Solid: completed 3k runs. Dashed: two Re10k examples stopped at the observed early plateau or decline.',
                 ha='center',fontsize=9,color='#475569')
        fig.tight_layout(rect=(0,.07,1,.83),w_pad=2)
        fig.savefig(out/filename,dpi=160,facecolor='white');plt.close(fig)


def held_detail(data,out):
    plt=plot_setup(); fig,axes=plt.subplots(1,2,figsize=(10.4,4.7))
    for ax,method,title in zip(axes,('vggt','da3'),('Early plateau','Early decline')):
        rows=[r for r in data['validation'] if identity(r)==('re10k-1',method)]
        steps=[r['iteration'] for r in rows]; values=[r['psnr'] for r in rows]
        best=max(rows,key=lambda r:(r['psnr'],-r['iteration']))
        early=max(rows[:2],key=lambda r:r['psnr'])
        ax.plot(steps,values,marker='o',color=COLORS[method],linewidth=1.8)
        ax.axhline(early['psnr'],ls='--',color='#64748B',lw=1)
        ax.set_title(f"Re10k-1 | {LABELS[method]}: {title}\n100: {values[0]:.4f} | 200: {values[1]:.4f}",fontsize=11,pad=10)
        low,high=min(values),max(values);span=max(high-low,.01)
        ax.set_ylim(low-.2*span,high+.32*span)
        ax.annotate(f"Best observed: {best['iteration']}",(best['iteration'],best['psnr']),
                    xytext=(-8 if best['iteration']>300 else 8,12),textcoords='offset points',
                    ha='right' if best['iteration']>300 else 'left',fontsize=9,color='#334155')
        ax.set_xlabel('Training steps');ax.set_ylabel('Validation PSNR (dB)');ax.grid(alpha=.2)
        ax.ticklabel_format(axis='y',useOffset=False,style='plain')
    fig.suptitle('Two early-training problems',fontsize=16,fontweight='bold',y=.99)
    fig.text(.5,.025,'Vertical axes have different scales. Dashed line: best of 100 and 200 steps. Curves stop at the last observed node.',
             ha='center',fontsize=8.5,color='#475569')
    fig.tight_layout(rect=(0,.075,1,.91),w_pad=2)
    fig.savefig(out/'held_detail.png',dpi=160,facecolor='white');plt.close(fig)


def budget_comparison(data,out):
    plt=plot_setup();rows=comparisons(data)
    fig,axes=plt.subplots(1,3,figsize=(14,6),sharey=True)
    labels=[f"{SCENE_LABELS[r['scene']]} / {LABELS[r['method']]}" for r in rows]
    for ax,metric,label in zip(axes,METRICS,('PSNR (dB)','SSIM','LPIPS-VGG')):
        # Show benefit of 3k in the same direction for all three metrics.
        values=[r['fixed3k_minus_15k_'+metric]*(-1 if metric=='lpips_vgg' else 1) for r in rows]
        ax.barh(range(len(rows)),values,color=['#27846C' if v>0 else '#B65E43' for v in values],height=.68)
        ax.axvline(0,color='#64748B',lw=.8);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        ax.set_yticks(range(len(rows)),labels);ax.set_title(label,fontsize=12,pad=10)
        ax.set_xlabel('15k − 3k (lower LPIPS is better)' if metric=='lpips_vgg' else '3k − 15k')
    axes[0].invert_yaxis()
    fig.suptitle('3k versus 15k: earlier training helps some metrics, longer training helps others',fontsize=14,fontweight='bold',y=.98)
    fig.text(.5,.91,'Positive / green = 3k better. Negative / orange = 15k better. Fixed-budget test scores, ten completed pairs.',
             ha='center',fontsize=10,color='#475569')
    wins=counts(data)['fixed3k_better_than_15k'];n=len(rows)
    late_lpips=sum(r['fixed3k_minus_15k_lpips_vgg']>0 for r in rows)
    fig.text(.5,.02,f"3k is higher in PSNR for {wins['psnr']}/{n} pairs and SSIM for {wins['ssim']}/{n}. 15k has lower LPIPS for {late_lpips}/{n} pairs.",ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.055,1,.88),w_pad=2)
    fig.savefig(out/'budget_comparison.png',dpi=160,facecolor='white');plt.close(fig)


def write_csv(path,rows,fields):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)


def stage_plate(source_zip,out):
    """Compose existing renders and their recorded per-view scores, without new rendering."""
    plt=plot_setup()
    with zipfile.ZipFile(source_zip) as archive:
        views=json.loads(archive.read('views.json'))
        expected={(m,s) for m,steps in [('vggt',(100,200,600)),('da3',(100,200,700))] for s in steps}
        if {(r['method'],r['iteration']) for r in views}!=expected or len(views)!=6:
            raise ValueError('Unexpected stage-plate views')
        fig,axes=plt.subplots(2,4,figsize=(11.2,7.7))
        reference=plt.imread(io.BytesIO(archive.read('reference.png')),format='png')
        for i,(method,steps) in enumerate((('vggt',(100,200,600)),('da3',(100,200,700)))):
            axes[i,0].imshow(reference);axes[i,0].set_title(f'Re10k-1 | {LABELS[method]}\nReference',fontsize=10,pad=7)
            for j,step in enumerate(steps,1):
                row=next(r for r in views if (r['method'],r['iteration'])==(method,step))
                expected_name=f'{method}_{step}.png'
                if row['render']!=expected_name:raise ValueError('Unexpected render name')
                axes[i,j].imshow(plt.imread(io.BytesIO(archive.read(expected_name)),format='png'))
                axes[i,j].set_title(f"{step} steps{' (last observed)' if j==3 else ''}\n{row['psnr']:.2f} dB",fontsize=10,pad=7)
            for ax in axes[i]:ax.set_axis_off()
        fig.suptitle('Early plateau and decline: the same validation view',fontsize=15,fontweight='bold',y=.99)
        fig.text(.5,.025,'Same reference view for both methods. PSNR labels describe this view; the curves report validation-set averages.',
                 ha='center',fontsize=9,color='#475569')
        fig.subplots_adjust(left=.02,right=.98,bottom=.08,top=.86,wspace=.04,hspace=.36)
        fig.savefig(out/'held_stages.png',dpi=180,facecolor='white');plt.close(fig)
    return views


def publish(data,out,stages=None,stage_source_zip=None):
    validate(data);data['comparison']=comparisons(data);data['counts']=counts(data)
    out.mkdir(parents=True,exist_ok=True)
    if stage_source_zip is not None:
        data['stage_plate_views']=stage_plate(stage_source_zip,out)
    (out/'public_data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    write_csv(out/'validation.csv',data['validation'],['scene','method','iteration','psnr','ssim','gs_seconds','gaussian_count','checkpoint_saved'])
    write_csv(out/'comparison.csv',data['comparison'],list(data['comparison'][0]))
    summary=[]
    for run in data['runs']:
        row={k:run[k] for k in ('scene','method','status','observed_nodes','saved_checkpoints','last_observed_iteration','best_observed_iteration',
                               'best_observed_validation_psnr','best_observed_gs_seconds','selected_iteration')}
        for group in ('fixed3k_test','validation_selected_test','fixed15k_test','runtime3k','runtime15k'):
            fields=METRICS if 'test' in group else ('initialization_seconds','gs_seconds','final_save_seconds','total_seconds')
            row.update({group+'_'+k:(run[group][k] if run[group] else None) for k in fields})
        summary.append(row)
    write_csv(out/'summary.csv',summary,list(summary[0]))
    curves(data,out);held_detail(data,out);budget_comparison(data,out)
    if stages is not None and stage_source_zip is None and Path(stages).resolve()!=(out/'held_stages.png').resolve():
        shutil.copyfile(stages,out/'held_stages.png')
    print(json.dumps({'output':str(out),'counts':data['counts']}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,help='Published self-contained JSON; redraw numeric charts and tables')
    parser.add_argument('--progress',type=Path,help='Internal accepted observations; source-export mode')
    parser.add_argument('--audit',type=Path)
    parser.add_argument('--late',type=Path,help='Fixed-15k public_data.json')
    parser.add_argument('--stages',type=Path,help='Existing same-view stage figure to retain')
    parser.add_argument('--stage-source-zip',type=Path,help='Seven existing preview PNGs and views.json; compose the stage figure without GPU rendering')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.data:
        if args.progress or args.audit or args.late:parser.error('Choose public redraw or source export')
        data=read(args.data)
    else:
        if not all((args.progress,args.audit,args.late)):parser.error('Source export requires --progress --audit --late')
        data=build(read(args.progress),read(args.audit),read(args.late))
    publish(data,args.output,args.stages,args.stage_source_zip)


if __name__=='__main__':
    main()
