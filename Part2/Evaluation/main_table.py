"""Table 2a/2b: separate Full and Sparse baseline/tuned values and paired deltas."""
from Part1.Evaluation.common import read_csv, number, table, SCENE_ORDER, SCENE_LABELS

METRICS = ('psnr', 'ssim', 'lpips', 'ate_rmse', 'initialization_seconds', 'total_seconds')


def generate(source, output):
    data = read_csv(source / 'main_results.csv')
    for mode in ('full', 'sparse'):
        rows, groups = [], []
        for scene in SCENE_ORDER:
            candidates = [r for r in data if r['dataset'] == scene and r['view_mode'] == mode and r['split'] == 'test']
            pair = {r['preset']: r for r in candidates}
            if len(pair) != len(candidates):
                raise ValueError('Multiple runs use the same preset; select one explicit baseline/tuned pair.')
            for preset in ('baseline', 'tuned'):
                if preset not in pair:
                    continue
                row = pair[preset]
                rows.append([SCENE_LABELS[scene], preset, *[
                    number(row.get(k), 4 if k in ('ssim', 'lpips', 'ate_rmse') else 3) for k in METRICS]])
                groups.append(scene)
            if set(pair) == {'baseline', 'tuned'}:
                differences = []
                for key in METRICS:
                    before, after = pair['baseline'].get(key), pair['tuned'].get(key)
                    delta = None if before in (None, '') or after in (None, '') else float(after) - float(before)
                    differences.append(number(delta, 4 if key in ('ssim', 'lpips', 'ate_rmse') else 3, signed=True))
                rows.append([SCENE_LABELS[scene], 'Delta', *differences])
                groups.append(None)
        table(['Scene', 'Parameters', 'PSNR ↑', 'SSIM ↑', 'LPIPS ↓', 'ATE ↓', 'Init. (s) ↓', 'Total (s) ↓'],
              rows, output / f'table2_{mode}', groups=groups,
              metric_directions={2: True, 3: True, 4: False, 5: False, 6: False, 7: False},
              caption=f'{mode.title()} inputs. Delta = tuned minus baseline.')
