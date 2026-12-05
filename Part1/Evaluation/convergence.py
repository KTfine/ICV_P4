"""Title-free validation progress through the paper's 3k comparison checkpoint."""
from Part1.Evaluation.common import read_csv, setup, SCENE_ORDER, SCENE_LABELS


METHOD_LABELS = {
    'colmap': 'COLMAP', 'da3': 'DA3', 'omega': 'VGGT-Omega', 'vggt': 'VGGT',
}
MAX_ITERATION = 3000
SAMPLE_INTERVAL = 200


def validation_records(source):
    """Select actual measurements on the 200-step grid; never fill missing data."""
    rows = read_csv(source / 'convergence.csv')
    if not rows or any(row['split'] != 'validation' for row in rows):
        raise ValueError('Convergence figure requires validation measurements.')
    rows = [row for row in rows if 0 <= int(row['iteration']) <= MAX_ITERATION
            and int(row['iteration']) % SAMPLE_INTERVAL == 0]
    if not rows:
        raise ValueError('No measured validation checkpoints at or before 3k.')
    return rows


def generate(source, output):
    rows = validation_records(source)
    scenes = [scene for scene in SCENE_ORDER if any(row['dataset'] == scene for row in rows)]
    plt = setup()
    fig, axes = plt.subplots(1, len(scenes), squeeze=False, figsize=(4.5 * len(scenes), 4.8))
    # Reserve separate bands below the axes for scene labels and the legend.
    fig.subplots_adjust(left=.055, right=.995, top=.97, bottom=.27, wspace=.28)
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
                marker='o', markersize=4,
            )
            legend_handles.setdefault(label, line)
        ax.set_xlim(0, MAX_ITERATION + 50)
        ax.set_xticks([0, 1000, 2000, MAX_ITERATION])
        ax.set_xlabel('Optimization steps')
        ax.xaxis.set_major_formatter(lambda step, _: f'{step / 1000:g}k')
        ax.set_ylabel('Validation PSNR (dB) ↑')
        ax.text(.5, -.20, f'({chr(97 + index)}) {SCENE_LABELS[scene]}',
                transform=ax.transAxes, ha='center', va='center', fontsize=11)

    fig.legend(list(legend_handles.values()), list(legend_handles),
               loc='lower center', bbox_to_anchor=(.5, .012),
               ncol=len(legend_handles), frameon=False, fontsize=10)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / 'convergence.png', bbox_inches='tight', pad_inches=.06)
    plt.close(fig)
