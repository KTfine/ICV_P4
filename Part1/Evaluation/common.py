"""Shared publication formatting; consumes stored values and never trains models."""
from pathlib import Path
import csv
import math
import textwrap

SCENE_ORDER=('waymo-405841','dl3dv-2','re10k-1','mip360-counter','mip360-garden')
SCENE_LABELS=dict(zip(SCENE_ORDER,('Waymo','DL3DV','Re10K','Counter','Garden')))


def read_csv(path):
    with Path(path).open(newline='') as stream:return list(csv.DictReader(stream))


def setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'savefig.dpi':180,
                         'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
    return plt


def number(value,digits=3,signed=False):
    if value is None or value=='':return '—'
    result=float(value)
    if not math.isfinite(result):raise ValueError('Nonfinite metrics cannot enter a publication table.')
    return f'{result:+.{digits}f}' if signed else f'{result:.{digits}f}'


def latex(value):
    s=str(value)
    for a,b in [('_',r'\_'),('%',r'\%'),('&',r'\&'),('#',r'\#')]:s=s.replace(a,b)
    return s.replace('↑',r'$\uparrow$').replace('↓',r'$\downarrow$').replace('Δ',r'$\Delta$').replace('✓',r'$\checkmark$').replace('✗','--').replace('—','--')


def table(headers,rows,destination,*,groups=None,metric_directions=None,caption=''):
    """Export an actual booktabs table and its README image; bold within matched groups."""
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    if not rows:raise ValueError('No rows for the table.')
    bold=set()
    if groups is not None:
        for group in dict.fromkeys(groups):
            if group is None:continue
            ids=[i for i,g in enumerate(groups) if g==group]
            for column,higher in (metric_directions or {}).items():
                values=[]
                for i in ids:
                    try:values.append((i,float(str(rows[i][column]).split(" ± ")[0])))
                    except (TypeError,ValueError):pass
                if values:
                    best=(max if higher else min)(v for _,v in values)
                    bold.update((i,column) for i,v in values if v==best)
    lines=[r'\begin{tabular}{'+'l'*len(headers)+'}',r'\toprule',' & '.join(map(latex,headers))+r' \\',r'\midrule']
    for i,row in enumerate(rows):
        cells=[(r'\textbf{'+latex(v)+'}') if (i,j) in bold else latex(v) for j,v in enumerate(row)]
        lines.append(' & '.join(cells)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    destination.with_suffix('.tex').write_text('\n'.join(lines)+'\n')
    widths=[max(len(str(h)),max(len(str(row[j])) for row in rows))+3 for j,h in enumerate(headers)]
    plt=setup();width=max(10,sum(widths)*.11);height=max(2,len(rows)*.30+1.2)
    fig,ax=plt.subplots(figsize=(width,height));ax.axis('off')
    t=ax.table(cellText=rows,colLabels=headers,colWidths=[v/sum(widths) for v in widths],loc='center',cellLoc='center')
    t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,1.5)
    for (i,j),cell in t.get_celld().items():
        cell.set_edgecolor('#d9dfe7');cell.set_linewidth(.45)
        if i==0:cell.set_facecolor('#e9eff7');cell.set_text_props(weight='bold')
        elif (i-1,j) in bold:cell.set_text_props(weight='bold')
    if caption:ax.set_title(caption,pad=12)
    fig.savefig(destination.with_suffix('.png'),bbox_inches='tight');plt.close(fig)


def render_plate(records,methods,destination,*,stage_by_method=None,view_mode=None,preset=None,
                 scene_order=SCENE_ORDER,scene_labels=None,caption='',preview_ids=None):
    """One fixed middle test view per scene, entire frames only, without crops or zooms."""
    from PIL import Image
    data=[r for r in records if r.get('split',r.get('evaluation_split'))=='test'
          and (not view_mode or r.get('view_mode')==view_mode)
          and (not preset or r.get('preset')==preset)]
    scenes=[s for s in scene_order if any(r['dataset']==s for r in data)]
    labels=SCENE_LABELS if scene_labels is None else scene_labels
    if not scenes:raise ValueError('No complete test images to visualize.')
    plt=setup();fig,axes=plt.subplots(len(methods)+1,len(scenes),squeeze=False,figsize=(4*len(scenes),2.7*(len(methods)+1)))
    for j,scene in enumerate(scenes):
        ids=sorted({r['image_id'] for r in data if r['dataset']==scene})
        image_id=preview_ids[scene] if preview_ids is not None else ids[(len(ids)-1)//2]
        if image_id not in ids:raise ValueError(f'Recorded preview is outside the test set: {scene}/{image_id}')
        available=[r for r in data if r['dataset']==scene and r['image_id']==image_id]
        reference=available[0].get('reference_path')
        if reference:
            reference=Path(reference)
            if not reference.is_absolute():reference=Path(__file__).resolve().parents[2]/reference
            with Image.open(reference) as source:gt=source.convert('RGB').copy()
        else:
            from Part2.Tools.data.dataset import scene_rgb_dir, prepare_rgb
            gt,_=prepare_rgb(scene,scene_rgb_dir(scene),image_id)
        axes[0,j].imshow(gt);axes[0,j].set_title(f'{labels[scene]} | {image_id}')
        for i,(key,label) in enumerate(methods.items(),1):
            matches=[r for r in available if r['method']==key and
                     (not stage_by_method or r.get('stage')==stage_by_method[key])]
            if not matches:raise ValueError(f'Missing matching test render: {scene}/{key}/{image_id}')
            chosen=next((r for r in matches if str(r.get('seed','42'))=='42'),None)
            if chosen is None:raise ValueError('The qualitative representative is fixed to seed 42.')
            if not chosen.get('render_path'):raise ValueError(f'Recorded preview render is unavailable: {scene}/{key}/{image_id}')
            render=Path(chosen['render_path'])
            if not render.is_absolute():render=Path(__file__).resolve().parents[2]/render
            with Image.open(render) as source:picture=source.convert('RGB').copy()
            if picture.size!=gt.size:raise ValueError('Reference and reconstruction resolutions differ.')
            axes[i,j].imshow(picture)
            axes[i,j].set_xlabel(f"PSNR {float(chosen['psnr']):.2f} dB",fontsize=9)
        for i,label in enumerate(['Ground Truth',*methods.values()]):
            axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
            if j==0:axes[i,j].set_ylabel(label,fontsize=11)
            for spine in axes[i,j].spines.values():spine.set_visible(False)
    if caption:fig.text(.5,.01,textwrap.fill(caption,width=110),ha='center',va='bottom',fontsize=9)
    fig.tight_layout(rect=(0,.045 if caption else 0,1,1));destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination,bbox_inches='tight');plt.close(fig)
