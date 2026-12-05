"""Table 4: controlled component removals at R2; multi-seed means and paired deltas."""
from statistics import mean, stdev
from Part1.Evaluation.common import read_csv, number, table, SCENE_ORDER, SCENE_LABELS

ARMS = (
    ('generation_base', 'Generation base'),
    ('without_had', 'Without HAD'),
    ('without_dropout', 'Without dropout'),
    ('without_artifixer', 'Without ArtiFixer'),
    ('ours', 'All components'),
)


def generate(source, output):
    data = read_csv(source / 'main_results.csv')
    rows, groups = [], []
    for scene in SCENE_ORDER:
        subset = [r for r in data if r['dataset'] == scene and r['split'] == 'test' and r['stage'] == 'R2']
        if not subset:
            raise ValueError(f'Missing ablation scene: {scene}')
        full = {r['seed']: r for r in subset if r['method'] == 'ours'}
        if not full:
            raise ValueError('The complete proposed method is required as the paired reference.')
        for arm, label in ARMS:
            matched = {r['seed']: r for r in subset if r['method'] == arm}
            if set(matched) != set(full):
                raise ValueError(f'Unmatched continuation seeds: {scene}/{arm}')
            if len([r for r in subset if r['method'] == arm]) != len(matched):
                raise ValueError('Duplicate ablation records.')
            first = next(iter(matched.values()))
            switches = ['✓' if first[k].lower() == 'true' else '—' for k in ('had', 'dropout', 'artifixer')]
            values = []
            for key in ('psnr', 'ssim', 'lpips'):
                numbers = [float(r[key]) for r in matched.values()]
                text = number(mean(numbers), 3 if key == 'psnr' else 4)
                if len(numbers) > 1:
                    text += ' ± ' + number(stdev(numbers), 3 if key == 'psnr' else 4)
                values.append(text)
            delta = mean(float(matched[s]['psnr']) - float(full[s]['psnr']) for s in full)
            rows.append([SCENE_LABELS[scene], label, *switches, *values, number(delta, 3, True)])
            groups.append(scene)
    table(['Scene', 'Method', 'HAD', 'Dropout', 'ArtiFixer', 'PSNR ↑', 'SSIM ↑', 'LPIPS ↓', 'Δ PSNR vs All ↑'],
          rows, output / 'table4_component_ablation', groups=groups,
          metric_directions={5: True, 6: True, 7: False},
          caption='R2, same R0 and generation/update budgets. Repeats vary continuation seed only.')
