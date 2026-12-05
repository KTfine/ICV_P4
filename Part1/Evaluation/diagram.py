"""Shared vector primitives for the three implementation-level paper diagrams.

All icons are schematic, not measured reconstructions. Figure generation needs
only Matplotlib and NumPy, so it also works without datasets or checkpoints.
"""
from pathlib import Path

import numpy as np

from Part1.Evaluation.common import setup


INK = '#233547'
MUTED = '#526575'
LINE = '#617485'
COLORS = {
    'data': ('#eef5fb', '#4779a3'),
    'model': ('#f2eff8', '#8064a2'),
    'geometry': ('#edf6f4', '#458579'),
    'optimize': ('#fcf3e6', '#b57e36'),
    'output': ('#edf5ec', '#66885b'),
    'neutral': ('#f5f7f9', '#7b8895'),
}


class PaperDiagram:
    """Use a 20-unit-wide canvas, with downward-positive layout coordinates."""

    def __init__(self, height):
        self.plt = setup()
        self.fig = self.plt.figure(figsize=(16, height * .8))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, 20), ylim=(height, 0), aspect='equal')
        self.ax.axis('off')
        self.height = height

    def text(self, x, y, value, *, size=11, weight='normal', color=INK,
             ha='left', va='center', background=None):
        return self.ax.text(
            x, y, value, fontsize=size, fontweight=weight, color=color,
            ha=ha, va=va, linespacing=1.45, zorder=8,
            bbox=None if background is None else dict(
                facecolor=background, edgecolor='none', pad=2),
        )

    def box(self, x, y, w, h, *, kind='neutral', fill=None, edge=None,
            linewidth=1, radius=.08, dashed=False, zorder=3):
        from matplotlib.patches import FancyBboxPatch
        bg, fg = COLORS[kind]
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle=f'round,pad=0,rounding_size={radius}',
            facecolor=fill or bg, edgecolor=edge or fg, linewidth=linewidth,
            linestyle=(0, (4, 3)) if dashed else '-', zorder=zorder,
        )
        self.ax.add_patch(patch)
        return patch

    def node(self, x, y, w, h, label, *, kind='neutral', size=13):
        self.box(x, y, w, h, kind=kind)
        self.text(x + w / 2, y + h / 2, label, size=size,
                  weight='bold', ha='center')

    def arrow(self, points, *, color=LINE, width=1.4, zorder=6, head=True):
        """Connect explicit ports; omit heads on shared branch trunks."""
        from matplotlib.patches import FancyArrowPatch
        from matplotlib.path import Path as MplPath
        if len(points) < 2:
            raise ValueError('A connection requires at least two points.')
        path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
        self.ax.add_patch(FancyArrowPatch(
            path=path, arrowstyle='-|>' if head else '-', mutation_scale=12,
            linewidth=width, color=color, zorder=zorder, joinstyle='miter',
        ))

    def junction(self, x, y):
        from matplotlib.patches import Circle
        self.ax.add_patch(Circle((x, y), .038, facecolor=LINE,
                                 edgecolor='none', zorder=7))

    def fusion(self, x, y):
        from matplotlib.patches import Circle
        self.ax.add_patch(Circle((x, y), .19, facecolor='white',
                                 edgecolor=LINE, linewidth=1.3, zorder=7))
        self.text(x, y, '+', size=17, ha='center')

    def images(self, x, y, w=1.6, h=1.15, *, count=3, kind='data'):
        """Generic RGB stack; does not depend on an arbitrary example scene."""
        from matplotlib.patches import Circle, Polygon
        bg, fg = COLORS[kind]
        for i in reversed(range(count)):
            dx, dy = i * .13, -i * .12
            self.box(x + dx, y + dy, w, h, fill='white', edge=fg,
                     radius=.025, zorder=3)
        self.box(x + .06, y + .06, w - .12, h - .12, fill=bg,
                 edge=bg, radius=0, zorder=4)
        self.ax.add_patch(Circle((x + w * .77, y + h * .28), h * .085,
                                 facecolor='#e8bb71', edgecolor='none', zorder=5))
        self.ax.add_patch(Polygon(
            [(x + .09, y + h - .09), (x + w * .37, y + h * .38),
             (x + w * .59, y + h * .68), (x + w * .75, y + h * .49),
             (x + w - .09, y + h - .09)],
            facecolor='#9cb7c7', edgecolor='none', zorder=5))

    def geometry(self, x, y, w, h, *, gaussian=False, cameras=False):
        """Schematic anisotropic primitives or a point cloud with cameras."""
        from matplotlib.patches import Ellipse, Polygon
        rng = np.random.default_rng(42)
        palette = ['#52958c', '#74a7b5', '#d1a56b', '#9b87b0', '#6d9678']
        for j in range(48):
            angle = rng.uniform(0, 2 * np.pi)
            radius = np.sqrt(rng.uniform(0, 1))
            px = x + w * (.50 + .31 * radius * np.cos(angle))
            py = y + h * (.49 + .31 * radius * np.sin(angle))
            if gaussian:
                self.ax.add_patch(Ellipse(
                    (px, py), w * rng.uniform(.06, .13), h * rng.uniform(.04, .09),
                    angle=float(rng.uniform(-70, 70)), facecolor=palette[j % 5],
                    edgecolor=palette[j % 5], linewidth=.45, alpha=.66, zorder=4))
            else:
                self.ax.plot(px, py, '.', color=palette[j % 5], ms=3, zorder=4)
        if cameras:
            for u, v, direction in [(.10, .18, 1), (.91, .23, -1), (.13, .85, 1)]:
                cx, cy = x + w * u, y + h * v
                shape = [(cx, cy), (cx + direction * .31, cy - .15),
                         (cx + direction * .31, cy + .15), (cx, cy)]
                self.ax.add_patch(Polygon(shape, closed=True, facecolor='#edf4fa',
                                         edgecolor='#4779a3', linewidth=1, zorder=5))

    def mask(self, x, y, size=.75):
        from matplotlib.patches import Rectangle
        values = np.array([[0, 0, 1, 1, .5], [0, .5, 1, 1, 1],
                           [.5, 1, 1, .5, 0], [1, 1, .5, 0, 0],
                           [1, .5, .5, 0, 0]])
        for row in range(5):
            for col in range(5):
                value = values[row, col]
                color = '#427a68' if value == 1 else '#a9c6bb' if value else '#edf2ef'
                self.ax.add_patch(Rectangle(
                    (x + col * size / 5, y + row * size / 5), size / 5, size / 5,
                    facecolor=color, edgecolor='white', lw=.5, zorder=5))

    def save(self, destination):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Keep the same canvas in raster and vector exports; no tight-bbox drift.
        self.fig.savefig(destination.with_suffix('.png'), dpi=220, facecolor='white')
        with self.plt.rc_context({'pdf.fonttype': 42}):
            self.fig.savefig(destination.with_suffix('.pdf'), facecolor='white',
                             metadata={'Title': destination.stem, 'Creator': 'Matplotlib'})
        self.plt.close(self.fig)
