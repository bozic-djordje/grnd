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
    ax.plot(x, y, color=ps.GROUNDING, label="Grounding")   # a colour says what the line is
    ax.plot(x, z, color=ps.TABULAR_SKILL, label=ps.capitalise(name))
    ax.set_xlabel("Vocabulary size")           # labels: first word capitalised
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

__all__ = ["use", "save", "DPI", "FIG_1COL", "FIG_1COL_WIDE", "TEXT_WIDTH", "GROUNDING", "RELABELLING", "TABULAR_SKILL", "DQN_SKILL", "INTERPOLATION", "NO_GENERALISATION", "UNASSIGNED", "capitalise",
           "step_axis", "log2_axis", "place_legend"]

# ============================================================================
# 1.  Colours
# ============================================================================
# A colour means one thing, in every figure.  Each plotting script has its own
# palette: the colours below for what they mean, and colours of its own (the k
# and kappa plots) that no other script uses.  Palettes were checked with the
# OKLab distance tests of a colour-blindness validator (Machado 2009 protan /
# deutan simulation, every pair of colours).
GROUNDING = "blue"                # a grounding result, against learning ones (lower is better)
RELABELLING = "red"               # the relabelling agent: generalisation by relabelling
# learning agents, in shades of brown
TABULAR_SKILL = "rosybrown"
DQN_SKILL = "peru"
INTERPOLATION = "goldenrod"       # generalisation by interpolation
NO_GENERALISATION = "saddlebrown"
UNASSIGNED = "0.45"               # grey: a series that has no colour in its script's palette
FRAME = "#2a2a2a"             # axes spines and ticks

# ============================================================================
# 2.  rcParams
# ============================================================================
DPI = 600
FIG_1COL = (3.25, 2.45)       # ICML \columnwidth
FIG_1COL_WIDE = (3.25, 1.625)  # \columnwidth, twice as wide as tall
TEXT_WIDTH = 6.75              # ICML \textwidth (both columns), in inches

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
    # a see-through white box behind the legend, faintly masking whatever runs under it
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "none",
    "legend.framealpha": 0.7,
    "legend.fancybox": False,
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
    # every series should take its colour from its script's palette; one that does not is grey
    mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=[UNASSIGNED])
    mpl.rcParams["figure.dpi"] = d
    mpl.rcParams["savefig.dpi"] = d
    return mpl.rcParams


def capitalise(text: str) -> str:
    """Sentence case, as every axis and legend label is: the first letter upper case, the rest as it is
    ("generalisation by relabelling" -> "Generalisation by relabelling", "dqn skills" -> "Dqn skills"). For names that
    come from data, such as folder names; maths ("$k = 4$") is left alone."""
    if not text or text.startswith("$"):
        return text
    return text[0].upper() + text[1:]


def save(fig, path, dpi: float | None = None, exact_size: bool = False):
    """Save a figure at the configured resolution on a white ground.

    By default the saved image is cropped to what is drawn (savefig.bbox
    "tight").  exact_size=True saves the whole figure at exactly its figsize
    instead; make the figure with layout="constrained" then, so its labels fit.
    """
    bbox = {"bbox_inches": fig.bbox_inches} if exact_size else {}
    fig.savefig(path, dpi=(DPI if dpi is None else dpi), facecolor="white", **bbox)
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
# where place_legend looks, in this order: the corners (right before left), then the sides, then the middle
LEGEND_LOCS = ["upper right", "upper left", "lower right", "lower left",
               "center right", "center left", "upper center", "lower center", "center"]
# share of the legend that may lie on a band: bands are see-through, so a little of one under the text is fine
BAND_TOLERANCE = 0.1


def _legend_clash(ax, leg):
    """How the legend meets the data: (lines it touches, share of it that lies on a band), or None if it does not
    fit inside the axes.  Only lines with a legend entry count, so guides without one (task-change lines and the
    like) may run under the legend; bands are the axes' filled areas, such as fill_between's."""
    fig = ax.figure
    box = leg.get_window_extent(fig.canvas.get_renderer())
    frame = ax.get_window_extent()
    if box.x0 < frame.x0 - 1 or box.x1 > frame.x1 + 1 or box.y0 < frame.y0 - 1 or box.y1 > frame.y1 + 1:
        return None
    px_per_pt = fig.dpi / 72
    hits = 0
    for line in ax.get_lines():
        if line.get_label().startswith("_"):
            continue
        # half a marker (or half the stroke) of clearance around the box
        pad = max(line.get_markersize(), line.get_linewidth()) / 2 * px_per_pt
        padded = Bbox.from_extents(box.x0 - pad, box.y0 - pad, box.x1 + pad, box.y1 + pad)
        if line.get_transform().transform_path(line.get_path()).intersects_bbox(padded, filled=False):
            hits += 1
    # the share of a grid of points over the box that falls on a band
    xs, ys = np.meshgrid(np.linspace(box.x0, box.x1, 24), np.linspace(box.y0, box.y1, 8))
    points = np.column_stack([xs.ravel(), ys.ravel()])
    on_band = np.zeros(len(points), dtype=bool)
    for collection in ax.collections:
        transform = collection.get_transform()
        for path in collection.get_paths():
            on_band |= transform.transform_path(path).contains_points(points)
    return hits, float(on_band.mean())


def _centre_in_gap(ax, leg, loc, step=0.01):
    """Move a legend placed on a side (loc "center right", "center left" or "center") up and down to the edges of
    the free space around it, and leave it halfway between them rather than at the middle of the axes."""
    x = 1.0 if "right" in loc else 0.0 if "left" in loc else 0.5
    start = _legend_clash(ax, leg)[1]

    def free(y):
        leg.set_bbox_to_anchor((x, y), transform=ax.transAxes)
        clash = _legend_clash(ax, leg)
        return clash is not None and clash[0] == 0 and clash[1] <= start

    top = bottom = 0.5
    while top + step <= 1 and free(top + step):
        top += step
    while bottom - step >= 0 and free(bottom - step):
        bottom -= step
    leg.set_bbox_to_anchor((x, (top + bottom) / 2), transform=ax.transAxes)


def place_legend(ax, grow: float = 0.12, max_grows: int = 6, **kw):
    """Put the legend inside the axes, where it touches no line and lies on little band.

    Tries every spot of LEGEND_LOCS in one column, then in two, and so on up
    to one row; the first that touches no line and has at most BAND_TOLERANCE
    of itself on a band wins (a legend on a side is then centred in the free
    space around it).  If none qualifies, the one clear of lines with least
    band is taken.  If every spot touches a line, the y-axis is extended
    upwards by `grow` of its height (on its own scale, so in decades on a log
    axis) to open room at the top, up to `max_grows` times.  If that is still
    not enough, the y-limits are restored and the legend goes above the axes.
    Keyword arguments (handles=..., say) go to ax.legend.
    """
    fig = ax.figure
    n = len(kw["handles"]) if "handles" in kw else len(ax.get_legend_handles_labels()[0])
    scale = ax.yaxis.get_transform()             # data -> axis scale (log, linear, ...)
    lo, hi = ax.get_ylim()
    for i in range(max_grows + 1):
        if i:
            a, b = scale.transform([lo, hi])
            ax.set_ylim(lo, scale.inverted().transform([b + i * grow * (b - a)])[0])
        least_band = None                         # (share on a band, loc, ncol) of the best spot clear of lines
        for ncol in range(1, n + 1):
            for loc in LEGEND_LOCS:
                leg = ax.legend(loc=loc, ncol=ncol, **kw)
                leg.set_in_layout(False)          # inside the axes: a layout engine need not make room for it
                fig.draw_without_rendering()
                clash = _legend_clash(ax, leg)
                if clash is None or clash[0]:
                    continue
                if clash[1] <= BAND_TOLERANCE:
                    break
                if least_band is None or clash[1] < least_band[0]:
                    least_band = (clash[1], loc, ncol)
            else:
                continue
            break                                 # a spot qualified
        else:
            if least_band is None:
                continue                          # every spot touches a line: grow the axis
            leg = ax.legend(loc=least_band[1], ncol=least_band[2], **kw)
            leg.set_in_layout(False)
            fig.draw_without_rendering()
            loc = least_band[1]
        if loc.startswith("center"):
            _centre_in_gap(ax, leg, loc)
        return leg

    ax.set_ylim(lo, hi)
    for ncol in range(n, 0, -1):                 # as many columns as fit the axes width
        leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=ncol, **kw)
        fig.draw_without_rendering()
        if leg.get_window_extent().width <= ax.get_window_extent().width:
            break
    return leg
