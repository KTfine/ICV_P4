"""Part 2 table, reconstruction comparison and separate flowchart."""
from pathlib import Path

def generate(source,output,*,table=True,images=True):
    from Part2.Evaluation import main_table, render_comparison, flowchart
    if table:main_table.generate(Path(source),Path(output))
    if images:render_comparison.generate(Path(source),Path(output))
    flowchart.generate(Path(source),Path(output))

def plot_run(number,options):
    if not options['enabled']:return
    from Part2.Tools.data.dataset import PART2
    source=PART2/'Result'
    # Validation runs retain numerical records but do not masquerade as test figures.
    from Part1.Evaluation.common import read_csv
    test_rows = [r for r in read_csv(source/'main_results.csv') if r['split']=='test']
    if not test_rows:return
    has_tuned = any(r.get('preset') == 'tuned' for r in test_rows)
    generate(source,PART2/'Output',table=options['metric_comparison'],images=options['image_comparison'] and has_tuned)
