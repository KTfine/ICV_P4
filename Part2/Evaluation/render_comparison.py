"""Whole-frame GT/Full/Sparse comparison with the tuned numerical recipe."""
from Part1.Evaluation.common import read_csv, render_plate

def generate(source,output):
    data=read_csv(source/'per_image_metrics.csv')
    previews={}
    for row in read_csv(source/'main_results.csv'):
        if row['split']!='test':continue
        scene,image_id=row['dataset'],row['preview_image_id']
        if scene in previews and previews[scene]!=image_id:
            raise ValueError('Baseline/tuned and Full/Sparse must share the same fixed preview.')
        previews[scene]=image_id
    for row in data:row['method']=row['view_mode']
    for preset in ('baseline','tuned'):
        if any(r.get('preset')==preset for r in data):
            render_plate(data,{'full':'Full','sparse':'Sparse'},output/f'part2_{preset}_render_comparison.png',preset=preset,preview_ids=previews)
