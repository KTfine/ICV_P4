"""Compact initializer-to-render diagram; experiment details belong in captions."""
from Part1.Evaluation.diagram import PaperDiagram


def generate(source, output):
    d = PaperDiagram(3.8)
    d.images(.55, 1.40, 1.55, 1.1)
    d.text(1.45, 3.35, 'Training views', size=12.5, ha='center')

    # A single grouped choice avoids suggesting that the four models are fused.
    d.box(3.10, .43, 3.2, 2.65, fill='#faf9fc', edge='#c6b9d7', dashed=True, zorder=0)
    for i, method in enumerate(('COLMAP', 'VGGT', 'VGGT-Omega', 'DA3')):
        d.node(3.30, .59 + i * .61, 2.80, .50, method, kind='model', size=12)
    d.text(4.70, 3.35, 'Initializer (one of)', size=12.5, ha='center')

    d.geometry(7.05, 1.05, 2.30, 1.72, cameras=True)
    d.text(8.20, 3.35, 'Cameras + points', size=12.5, ha='center')
    d.node(10.12, 1.25, 2.85, 1.50, '3DGS\noptimization', kind='optimize', size=14)
    d.geometry(13.72, 1.12, 2.45, 1.70, gaussian=True)
    d.text(14.94, 3.35, 'Gaussian scene', size=12.5, ha='center')
    d.images(17.40, 1.40, 1.55, 1.10, count=2, kind='output')
    d.text(18.25, 3.35, 'Test renders', size=12.5, ha='center')

    for left, right in ((2.43, 3.10), (6.30, 7.02), (9.40, 10.12),
                        (12.97, 13.72), (16.20, 17.40)):
        d.arrow([(left, 2.0), (right, 2.0)])
    d.save(output / 'part1_pipeline.png')
