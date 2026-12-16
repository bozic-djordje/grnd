"""
paperstyle.py — figure style for the referential grounding paper.

Built up incrementally from deprecated/paperstyle.py: only what the current
experiment plots need lives here.

Typical use
-----------
    import matplotlib.pyplot as plt
    from plotting import paperstyle as ps

    ps.use(scale=0.85)
    fig, ax = plt.subplots(figsize=ps.FIG_1COL)
    ax.plot(x, y, color=ps.OURS)               # ours vs theirs: ours is red
    ax.plot(x, z, color=ps.other(0))           # the others: brown, salmon
    ax.plot(x, w, color=ps.colour(0))          # modes of one approach
    ps.save(fig, "plotting/figures/name.png")
"""
from __future__ import annotations

import functools
import math

import numpy as np
import matplotlib as mpl
from matplotlib.ticker import (Locator, LogFormatterMathtext, MultipleLocator,
                               NullFormatter)
from matplotlib.transforms import Bbox

__all__ = ["use", "save", "DPI", "FIG_1COL", "OURS", "OTHERS", "other", "MODES", "colour",
           "step_axis", "log2_axis", "place_legend"]

# ============================================================================
# 1.  Colours
# ============================================================================
# Two palettes, chosen by what a plot compares.  Both were checked with the
# OKLab distance tests of a colour-blindness validator (Machado 2009 protan /
# deutan simulation, every pair of colours).
#
# Our result against others': red is reserved for our approach, in every
# figure; the others are brown and salmon (never red, however many there are).
# Red and saddlebrown are the closest pair for protanopes, so keep a legend.
OURS = "red"
OTHERS = ["saddlebrown", "darksalmon"]
# MODES: modes of one approach, none better than another.  Every pair stays apart
# with normal and with colour-blind vision; the closest pair for protanopes,
# darkorchid and blue, comes last so plots of up to three lines never use both.
MODES = ["rosybrown", "midnightblue", "peru", "purple"]
# MODES = ["midnightblue", "seagreen", "darkorchid", "blue"]   # previous choice
FRAME = "#2a2a2a"             # axes spines and ticks

# ============================================================================
# 2.  rcParams
# ============================================================================
DPI = 600
FIG_1COL = (3.25, 2.45)       # ICML \columnwidth

_BASE_RC = {
    "font.family": "serif",
    "font.serif": ["TeX Gyre Termes", "Liberation Serif", "Nimbus Roman",
                   "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.6,
    "axes.edgecolor": FRAME,
    "axes.labelcolor": "#000000",
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.grid": False,
    "axes.titlepad": 7,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
    "xtick.color": FRAME, "ytick.color": FRAME,
    "lines.markeredgewidth": 0.0,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,       # TrueType in PDFs; Type 3 fails venue font checks
}


def use(dpi: float | None = None, scale: float = 1.0):
    """Apply the paper style.

    scale  multiplies every type size and stroke width: 1.0 for full-width
           figures, roughly 0.85 for single-column ones.
    """
    d = DPI if dpi is None else dpi
    mpl.rcdefaults()
    mpl.rcParams.update(_BASE_RC)
    mpl.rcParams.update({
        "font.size": 9.5 * scale,
        "axes.titlesize": 10 * scale,
        "legend.fontsize": 8.5 * scale,
        "xtick.labelsize": 9.0 * scale,
        "ytick.labelsize": 9.0 * scale,
        "lines.linewidth": 1.0 * scale,
        "lines.markersize": 3.2 * scale,
        "xtick.major.size": 3.6 * scale,
        "ytick.major.size": 3.6 * scale,
        "xtick.minor.size": 2.0 * scale,
        "ytick.minor.size": 2.0 * scale,
    })
    mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=MODES)
    mpl.rcParams["figure.dpi"] = d
    mpl.rcParams["savefig.dpi"] = d
    return mpl.rcParams


def colour(i: int) -> str:
    """Colour of the i-th mode (MODES), wrapping around the palette."""
    return MODES[i % len(MODES)]


def other(i: int) -> str:
    """Colour of the i-th approach that is not ours (OTHERS), wrapping around them; never red."""
    return OTHERS[i % len(OTHERS)]


def save(fig, path, dpi: float | None = None):
    """Save a figure at the configured resolution on a white ground."""
    fig.savefig(path, dpi=(DPI if dpi is None else dpi), facecolor="white")
    return path


# ============================================================================
# 3.  Axis conventions
# ============================================================================
class _Pow2Locator(Locator):
    """Ticks at 2^e for e a multiple of `every`.  every=None picks the
    smallest power-of-two stride that leaves at most `max_ticks` ticks, so
    labelled ticks fall on even exponents (then multiples of 4, ...)."""

    def __init__(self, every=None, max_ticks=8):
        self.every, self.max_ticks = every, max_ticks

    def __call__(self):
        return self.tick_values(*self.axis.get_view_interval())

    def tick_values(self, vmin, vmax):
        vmin, vmax = sorted((vmin, vmax))
        if vmax <= 0:
            return []
        e0 = math.ceil(math.log2(max(vmin, np.finfo(float).tiny)))
        e1 = math.floor(math.log2(vmax))
        every = self.every
        if every is None:
            every = 1
            while (e1 // every - math.ceil(e0 / every) + 1) > self.max_ticks:
                every *= 2
        return [2.0 ** e for e in range(e0, e1 + 1) if e % every == 0]


def step_axis(ax, values, which="x", max_ticks=8):
    """Linear axis for values sampled on a regular grid: a short tick at every
    sampled value, and a label on every n-th one counted from the first, with
    n the smallest that leaves at most `max_ticks` labels."""
    vals = sorted({int(v) for v in values})
    step = functools.reduce(math.gcd, (b - a for a, b in zip(vals, vals[1:])), 0) or 1
    n = 1
    while (vals[-1] - vals[0]) // (step * n) + 1 > max_ticks:
        n += 1
    axis = ax.xaxis if which == "x" else ax.yaxis
    axis.set_major_locator(MultipleLocator(step * n, offset=vals[0] % (step * n)))
    axis.set_minor_locator(MultipleLocator(step, offset=vals[0] % step))
    return ax


def log2_axis(ax, which="x"):
    """Log-2 scale with a tick at every power of two.  Labels (2^n) go on
    every power, or on every second / fourth one when they would crowd;
    the powers in between keep a short unlabelled tick."""
    axis = ax.xaxis if which == "x" else ax.yaxis
    (ax.set_xscale if which == "x" else ax.set_yscale)("log", base=2)
    axis.set_major_locator(_Pow2Locator())
    axis.set_major_formatter(LogFormatterMathtext(base=2))
    axis.set_minor_locator(_Pow2Locator(every=1))
    axis.set_minor_formatter(NullFormatter())
    return ax


# ============================================================================
# 4.  Legend
# ============================================================================
def _legend_hits_lines(ax, leg) -> bool:
    """Whether the legend box touches any plotted line or marker."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    box = leg.get_window_extent(renderer)
    px_per_pt = fig.dpi / 72
    for line in ax.get_lines():
        # half a marker (or half the stroke) of clearance around the box
        pad = max(line.get_markersize(), line.get_linewidth()) / 2 * px_per_pt
        padded = Bbox.from_extents(box.x0 - pad, box.y0 - pad, box.x1 + pad, box.y1 + pad)
        path = line.get_transform().transform_path(line.get_path())
        if path.intersects_bbox(padded, filled=False):
            return True
    return False


def place_legend(ax, grow: float = 0.12, max_grows: int = 6, **kw):
    """Put the legend where it touches no line.

    Tries matplotlib's "best" spot first.  If every spot touches a line, the
    y-axis is extended upwards by `grow` of its height (on its own scale, so
    in decades on a log axis) to open room at the top, up to `max_grows`
    times.  If that is still not enough, the y-limits are restored and the
    legend goes above the axes.
    """
    fig = ax.figure
    leg = ax.legend(loc="best", **kw)
    fig.draw_without_rendering()
    scale = ax.yaxis.get_transform()             # data -> axis scale (log, linear, ...)
    lo, hi = ax.get_ylim()
    for i in range(max_grows + 1):
        if not _legend_hits_lines(ax, leg):
            return leg
        if i == max_grows:
            break
        a, b = scale.transform([lo, hi])
        ax.set_ylim(lo, scale.inverted().transform([b + (i + 1) * grow * (b - a)])[0])
        fig.draw_without_rendering()

    ax.set_ylim(lo, hi)
    n = len(ax.get_legend_handles_labels()[0])
    for ncol in range(n, 0, -1):                 # as many columns as fit the axes width
        leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=ncol, **kw)
        fig.draw_without_rendering()
        if leg.get_window_extent().width <= ax.get_window_extent().width:
            break
    return leg
