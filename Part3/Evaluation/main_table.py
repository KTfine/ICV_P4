"""Table 3: five-scene Sparse reconstruction under one fixed test protocol."""
from Part1.Evaluation.common import read_csv, number, table, SCENE_ORDER, SCENE_LABELS

METHODS = (
    ('tuned_i3dgs', 'R0', 'Tuned i3dgs'),
    ('real_only', 'R2', '+ Real-only updates'),
    ('ours', 'R1', '+ Proposed (R1)'),
    ('ours', 'R2', '+ Proposed (R2)'),
    ('tuned_i3dgs_hibs', 'final', '+ Official HIBS'),
)
METRICS = ('psnr', 'ssim', 'lpips', 'ate_rmse', 'total_seconds')


def generate(source, output):
    data = read_csv(source / 'main_results.csv')
    rows, groups = [], []
    for scene in SCENE_ORDER:
        for method, stage, label in METHODS:
            matches = [r for r in data if r['dataset'] == scene and r['method'] == method
                       and r['stage'] == stage and r['split'] == 'test' and str(r['seed']) == '42']
            if not matches:
                raise ValueError(f'Main comparison is incomplete: {scene}/{method}/{stage}.')
            if len(matches) != 1:
                raise ValueError('Duplicate main-comparison records.')
            r = matches[0]
            rows.append([SCENE_LABELS[scene], label, *[
                number(r.get(k), 4 if k in ('ssim', 'lpips', 'ate_rmse') else 3 if k == 'psnr' else 2) for k in METRICS]])
            groups.append(scene)
    table(['Scene', 'Method', 'PSNR ↑', 'SSIM ↑', 'LPIPS ↓', 'ATE ↓', 'Time (s)*'],
          rows, output / 'table3_sparse_methods', groups=groups,
          metric_directions={2: True, 3: True, 4: False, 5: False},
          caption='Sparse/test. Fixed continuation cameras; HIBS reconstructs independently.\n* Recorded costs; historical/cache timing is not a controlled speed benchmark.')
