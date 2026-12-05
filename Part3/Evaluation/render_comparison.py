"""Full-frame qualitative comparison with a fixed test image per scene."""
from Part1.Evaluation.common import read_csv, render_plate


def generate(source, output):
    render_plate(read_csv(source / 'per_image_metrics.csv'), {
        'tuned_i3dgs': 'Tuned i3dgs (R0)',
        'real_only': '+ Real-only (R2)',
        'tuned_i3dgs_hibs': '+ HIBS',
        'ours': '+ Proposed (R2)',
    }, output / 'part3_render_comparison.png', stage_by_method={
        'tuned_i3dgs': 'R0', 'real_only': 'R2', 'tuned_i3dgs_hibs': 'final', 'ours': 'R2'})
