"""Independent validation convergence figure; never mix it with rendering comparisons."""
from Part1.Evaluation.common import read_csv, setup, SCENE_ORDER, SCENE_LABELS

def generate(source,output):
    rows=read_csv(source/'convergence.csv')
    if any(r['split']!='validation' for r in rows):raise ValueError('Convergence figure requires validation measurements.')
    scenes=[s for s in SCENE_ORDER if any(r['dataset']==s for r in rows)]
    plt=setup();fig,axes=plt.subplots(1,len(scenes),squeeze=False,figsize=(4.5*len(scenes),3.3))
    for ax,scene in zip(axes[0],scenes):
        for method in sorted({r['method'] for r in rows if r['dataset']==scene}):
            group=sorted([r for r in rows if r['dataset']==scene and r['method']==method],key=lambda r:int(r['iteration']))
            ax.plot([int(r['iteration']) for r in group],[float(r['psnr']) for r in group],label=method)
        if any(r.get('comparison_iteration') for r in rows):
            ax.axvline(3000,color='0.45',linestyle='--',linewidth=.8)
        ax.set_title(SCENE_LABELS[scene]);ax.set_xlabel('Optimization steps');ax.set_ylabel('Validation PSNR (dB) ↑');ax.legend(frameon=False)
    output.mkdir(parents=True,exist_ok=True)
    if any(r.get('comparison_iteration') for r in rows):fig.suptitle('Matched validation trajectories; dashed line = 3k comparison checkpoint',fontsize=10)
    fig.tight_layout();fig.savefig(output/'convergence.png',bbox_inches='tight');plt.close(fig)
