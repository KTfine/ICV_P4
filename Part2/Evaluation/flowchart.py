"""Native incremental i3dgs, with one visible loop and no evaluation wiring."""
from Part1.Evaluation.diagram import PaperDiagram, MUTED


def generate(source, output):
    d = PaperDiagram(4.30)
    d.images(.55, 1.55, 1.55, 1.10, count=4)
    d.text(1.50, 3.48, 'Full / Sparse', size=12.5, ha='center')

    d.box(3.15, .30, 10.15, 3.70, fill='#fafbfc', edge='#bdcad4', dashed=True, zorder=0)
    d.text(8.225, .73, 'i3dgs', size=14, weight='bold', ha='center')
    d.node(3.45, 1.45, 2.50, 1.35, 'Bootstrap', kind='model', size=13)
    d.node(6.65, 1.45, 2.65, 1.35, 'Keyframe\nregistration + BA', kind='geometry', size=12)
    d.node(10.00, 1.45, 2.95, 1.35, 'Gaussian\nupdate', kind='optimize', size=13)
    d.node(13.95, 1.45, 2.45, 1.35, 'Fine-tuning', kind='optimize', size=13)
    d.text(15.175, 3.48, 'Tuned only', size=11.5, color=MUTED, ha='center')
    d.images(17.55, 1.55, 1.55, 1.10, count=2, kind='output')
    d.text(18.35, 3.48, 'Test renders', size=12.5, ha='center')

    for left, right in ((2.55, 3.45), (5.95, 6.65), (9.30, 10.00),
                        (12.95, 13.95), (16.40, 17.55)):
        d.arrow([(left, 2.125), (right, 2.125)])
    d.arrow([(11.475, 2.8), (11.475, 3.62), (7.975, 3.62), (7.975, 2.8)], width=1.25)
    d.text(9.725, 3.28, 'Next frame', size=11.5, color=MUTED, ha='center')
    d.save(output / 'part2_pipeline.png')
