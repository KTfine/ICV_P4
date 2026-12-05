"""Generate publication tables and full-frame figures from completed CSV records."""
from pathlib import Path
from Part1.Evaluation.common import read_csv


def generate(source, output):
    from Part3.Evaluation import main_table, ablation_table, render_comparison, flowchart
    source, output = Path(source), Path(output)
    data = read_csv(source / 'main_results.csv')
    data = [r for r in data if r['split']=='test']
    if not data:raise ValueError('Publication exports require measured test results.')
    arms = {r['method'] for r in data}
    if {'tuned_i3dgs', 'real_only', 'ours', 'tuned_i3dgs_hibs'} <= arms:
        main_table.generate(source, output)
        render_comparison.generate(source, output)
    if {'ours','without_had','without_dropout','without_artifixer','generation_base'} <= arms:
        ablation_table.generate(source, output)
    flowchart.generate(source, output)
