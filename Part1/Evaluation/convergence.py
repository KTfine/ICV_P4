"""Title-free validation curves with one shared legend outside the axes."""
from Part1.Evaluation.common import read_csv, setup, SCENE_ORDER, SCENE_LABELS


METHOD_LABELS = {
    'colmap': 'COLMAP', 'da3': 'DA3', 'omega': 'VGGT-Omega', 'vggt': 'VGGT',
}


def generate(source, output):
    rows = read_csv(source / 'convergence.csv')
    if not rows or any(row['split'] != 'validation' for row in rows):
        raise ValueError('Convergence figure requires validation measurements.')
    scenes = [scene for scene in SCENE_ORDER if any(row['dataset'] == scene for row in rows)]
    plt = setup()
    fig, axes = plt.subplots(1, len(scenes), squeeze=False, figsize=(4.5 * len(scenes), 4.0))
    # Reserve separate bands below the axes for scene labels and the legend.
    fig.subplots_adjust(left=.055, right=.995, top=.97, bottom=.32, wspace=.28)
    legend_handles = {}
    for index, (ax, scene) in enumerate(zip(axes[0], scenes)):
        scene_rows = [row for row in rows if row['dataset'] == scene]
        for method in sorted({row['method'] for row in scene_rows}):
            group = sorted(
                [row for row in scene_rows if row['method'] == method],
                key=lambda row: int(row['iteration']),
            )
            label = METHOD_LABELS.get(method, method)
            line, = ax.plot(
                [int(row['iteration']) for row in group],
                [float(row['psnr']) for row in group], label=label,
            )
            legend_handles.setdefault(label, line)
        checkpoints = sorted({int(row['comparison_iteration']) for row in scene_rows
                              if row.get('comparison_iteration')})
        for step in checkpoints:
            label = f'{step / 1000:g}k checkpoint'
            marker = ax.axvline(step, color='0.45', linestyle='--', linewidth=.8, label=label)
            legend_handles.setdefault(label, marker)
        ax.set_xlabel('Optimization steps')
        ax.xaxis.set_major_formatter(lambda step, _: f'{step / 1000:g}k')
        ax.set_ylabel('Validation PSNR (dB) ↑')
        ax.text(.5, -.30, f'({chr(97 + index)}) {SCENE_LABELS[scene]}',
                transform=ax.transAxes, ha='center', va='center', fontsize=11)

    fig.legend(list(legend_handles.values()), list(legend_handles),
               loc='lower center', bbox_to_anchor=(.5, .012),
               ncol=len(legend_handles), frameon=False, fontsize=10)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / 'convergence.png', bbox_inches='tight', pad_inches=.06)
    with plt.rc_context({'pdf.fonttype': 42}):
        fig.savefig(output / 'convergence.pdf', bbox_inches='tight', pad_inches=.06)
    plt.close(fig)
