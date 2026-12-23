"""
shapes_overview.py — the figure that explains the Shapes environment.

a) Two tasks in one 3x3 layout (agent in the centre, referents bottom left and top right) and the utterances that
   ask for them. An utterance is a command (c_1, c_2) followed by a referring expression (u) of the target referent;
   braces under the utterance mark the two parts.
b) The state of task 2 as the agent sees it: one box per factor X_j holding its value, the factor's type above it
   (types alternate between two rows, so their names do not collide) and X_j below. The state is the one Shapes
   returns for task 2's layout in a colour/shape env (m=2, k=3) on the 3x3 grid: 2 referents x (colour, shape, loc)
   + agent loc + picked = 8 factors. Shapes' property_names(2) calls property 0 size, not colour, but a feature's
   value depends only on the property's index, so the values are those of a colour/shape env. Braces under the
   factors group them by what they describe (env.REF): each referent, drawn as in its grid with its index (the
   referent-indexing function) on it in white, and the agent. Under
   the state's outline, right-aligned with it and in its colour, the env's parameters: m properties, k feature
   names per property, kappa referents (the objects in the scene, the target included).
c) Words and features: per property, its words (the vocabulary) beside their features (Shapes' code), a brace to
   the property's factor type (as in b) on their right. The target's rows have a grey band, and a legend under
   them gives the referring expression u (the target's words) and the property specification sigma (their
   features), one above the other. Words and features are side by side, not mapped: the map between them is not
   what is learnt.

The panels sit side by side, each a third of the text width and 1/4 of it tall. Task 2's column in a) and its state
in b) are outlined together, by a dotted line that narrows like a funnel from the one to the other. c) stands as far
from b) as b) from a), left of its panel's centre; the full figure is cut on the right, to the margin a) has on its
left.

Every panel is drawn on an axes whose data units are inches, with the panel letter in its bottom left corner. The
grids are the environment's own scene (Shapes.scene) drawn as vector patches, so they look as the env renders itself. Text is set with mathtext, which has no \\underbrace: the braces are paths
drawn under the measured extent of the words they mark.

    PYTHONPATH=. python plotting/shapes_overview.py           # every panel written so far
    PYTHONPATH=. python plotting/shapes_overview.py --panels a

Saves each panel, plotting/figures/shapes_overview_<panel>.{png,pdf}, and with more than one panel the panels side by
side: plotting/figures/shapes_overview.{png,pdf} for all of them, else shapes_overview_<panels>.{png,pdf}.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D, Bbox

from plotting import paperstyle as ps
from shapes.shapes import GRID_FRAME, GRID_LINE, PROPERTIES, Shapes, _agent_prims

FIGURE_NAME = "shapes_overview"
OUT_DIR = Path(__file__).resolve().parent / "figures"
# panel widths and height, inches: side by side the three span the text width, the whole 4 times as wide as tall
PANEL_W = {letter: ps.TEXT_WIDTH / 3 for letter in "abc"}
PANEL_H = ps.TEXT_WIDTH / 4
SCALE = 0.85               # paperstyle type scale: 8 pt text, as in the single-column figures
INK = "#000000"

# ---- panel a): the tasks --------------------------------------------------------------------------------------------
GRID = 3                    # 3x3 Shapes, agent in the centre
LOCS = [(2, 0), (0, 2)]     # referent cells (row, col), row 0 at the top: bottom left, top right
SIZE = "big"                # every referent has the same size; the utterances do not name it
TASKS = [  # title, (colour, shape) of the referent at each of LOCS, command, referring expression, command symbol
    ("Task 1", [("red", "square"), ("red", "triangle")], "Go to a", "red square", r"$c_1$"),
    ("Task 2", [("blue", "circle"), ("red", "square")], "Pick up a", "red square", r"$c_2$"),
]
REFEXP_SYMBOL = r"$u$"
CELL = 0.31                 # grid cell, inches
K = 3                       # feature names per property: red, green, blue / square, triangle, circle

# ---- panel b): the state of task 2 ----------------------------------------------------------------------------------
STATE_TASK = 1              # index into TASKS
STATE_PROPERTIES = ("colour", "shape")
# factor type label of the state env (env.TYPE): properties 0 and 1, loc, picked
TYPE_NAMES = ["colour", "shape", "loc", "pick"]
# blue-greys at slategrey's OKLCh hue and chroma, OKLab lightness 0.32, 0.46, 0.60, 0.74: evenly spread (OKLab
# distance 0.14 between neighbours), the lightest still 2.3:1 against white
TYPE_COLOURS = {"colour": "#263442", "shape": "#728292", "loc": "#4b5a69", "pick": "#9cadbe"}
TYPE_FONT = 1.0             # factor-type labels, relative to font.size
BOX = 0.22                  # factor box, inches; small enough to leave a gap for the outline's taper before the state
BOX_LW = 0.6
ICON_CELL = 0.8 * CELL      # the referent and agent icons under the state: drawn as in a cell this wide, inches
INDEX_FONT = 0.75           # the referent index on each referent icon, relative to font.size

# ---- the composite: panels side by side, Task 2 and its state outlined together -------------------------------------
OUTLINE_PAD = 0.04          # between the outlined elements and the outline, inches
OUTLINE_COLOUR, OUTLINE_LW = "dimgrey", 1.0   # #696969: text in it is 5.5:1 against white
OUTLINE_DOTS = (0, (0.01, 2.2))   # round dots (near-zero dashes with round caps), 2.2 line widths apart
TAPER = 1.0                 # the outline narrows over this fraction of the gap between Task 2 and the state

# ---- panel c): the semantic map ------------------------------------------------------------------------------------
ROW_PITCH = 1.3             # between the list's rows, em
GROUP_GAP = 0.45            # extra space between the properties' groups of rows, em
COL_GAP = 1.2               # between the two columns, em
HEADERS = ("Words", "Features")
LEGEND_PLUS = 1.0           # the legend (u, sigma): this many points above font.size
HIGHLIGHT_ALPHA = 0.18      # the target's rows: a band in the outline's grey at this opacity


# ---- drawing helpers ------------------------------------------------------------------------------------------------
def panel_axes(fig, letter, rect=(0, 0, 1, 1)):
    """An axes over rect (figure fractions) for panel `letter`, in inches (origin its bottom left)."""
    ax = fig.add_axes(rect)
    ax.set_xlim(0, PANEL_W[letter])
    ax.set_ylim(0, PANEL_H)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def drawn_since(ax, before):
    """The artists added to ax since its children were `before`."""
    return [a for a in ax.get_children() if a not in before]


def extent_data(ax, artists):
    """(x0, y0, x1, y1) of the artists' union in ax's data units (a panel's inches)."""
    renderer = ax.figure.canvas.get_renderer()
    bb = Bbox.union([a.get_window_extent(renderer) for a in artists]).transformed(ax.transData.inverted())
    return bb.x0, bb.y0, bb.x1, bb.y1


def extent_inches(artists):
    """(x0, y0, x1, y1) of the artists' union, figure inches from the bottom left."""
    fig = artists[0].figure
    renderer = fig.canvas.get_renderer()
    bb = Bbox.union([a.get_window_extent(renderer) for a in artists])
    return bb.x0 / fig.dpi, bb.y0 / fig.dpi, bb.x1 / fig.dpi, bb.y1 / fig.dpi


def panel_letter(ax, letter):
    ax.text(0.01, 0.01, f"{letter})", ha="left", va="bottom", fontsize=plt.rcParams["axes.titlesize"], color=INK)


def text_extent(ax, s, fontsize):
    """(width, height, descent) of the ink of s at fontsize, inches: the figure's serif, or mathtext if s starts
    with $. Height counts the descent."""
    fig = ax.figure
    w, h, d = fig.canvas.get_renderer().get_text_width_height_descent(s, FontProperties(size=fontsize),
                                                                      ismath=s.startswith("$"))
    return w / fig.dpi, h / fig.dpi, d / fig.dpi


def text_centred(ax, x, y, s, fontsize, color=INK, zorder=2):
    """s drawn as outlines (a path, not text) with the centre of its ink at (x, y). As text it would not land where
    it was measured in the pdf: vector backends lay mathtext out in a box rounded up to whole points
    (mathtext's to_vector), which moves a small glyph by up to 1 pt, off the centre of a box or an icon."""
    path = TextPath((0, 0), s, size=fontsize, prop=FontProperties(size=fontsize))  # in points
    bb = path.get_extents()
    to_axes = Affine2D().translate(-(bb.x0 + bb.x1) / 2, -(bb.y0 + bb.y1) / 2).scale(1 / 72).translate(x, y)
    return ax.add_patch(PathPatch(path, transform=to_axes + ax.transData, facecolor=color, edgecolor="none",
                                  zorder=zorder))


def env_for(colour_shapes):
    """A 3x3 Shapes env reset to referents of the given (colour, shape), one at each of LOCS."""
    env = Shapes(m=3, k=K, H=GRID, W=GRID, locs=LOCS)  # properties: size, colour, shape
    words = dict(zip(LOCS, colour_shapes))
    feats = [[env.feat_names[p].index(w) for p, w in enumerate((SIZE, *words[loc]))] for loc in env.locs]
    env.reset(options={"referents": feats})
    return env


def state_env(colour_shapes):
    """A 3x3 colour/shape Shapes env (m=2) reset to referents of the given (colour, shape), one at each of LOCS;
    returns it and its state."""
    env = Shapes(m=len(STATE_PROPERTIES), k=K, H=GRID, W=GRID, locs=LOCS)
    words = dict(zip(LOCS, colour_shapes))
    feats = [[PROPERTIES[p].index(w) for p, w in zip(STATE_PROPERTIES, words[loc])] for loc in env.locs]
    s, _ = env.reset(options={"referents": feats})
    return env, s


def draw_prims(ax, prims, ox, oy, cell):
    """Scene primitives (cell units, y down, as Shapes.scene gives them) with their origin at (ox, oy), inches."""
    for p in prims:
        if "circ" in p:
            cx, cy, r = p["circ"]
            patch = Circle((ox + cx * cell, oy - cy * cell), r * cell)
        else:
            patch = Polygon(np.c_[ox + p["pts"][:, 0] * cell, oy - p["pts"][:, 1] * cell], closed=True)
        patch.set(facecolor=p["face"] or "none", edgecolor=p["edge"] or "none", linewidth=72 * p["lw"] * cell,
                  joinstyle="round", zorder=2)
        ax.add_patch(patch)


def prims_bounds(prims):
    """(lower, upper) corners of the primitives' outlines, cell units, y down."""
    lo, hi = [], []
    for p in prims:
        if "circ" in p:
            cx, cy, r = p["circ"]
            lo.append((cx - r, cy - r))
            hi.append((cx + r, cy + r))
        else:
            lo.append(p["pts"].min(0))
            hi.append(p["pts"].max(0))
    return np.min(lo, 0), np.max(hi, 0)


def draw_env(ax, env, x0, y0, cell=CELL):
    """The env's scene with its bottom left corner at (x0, y0): grid lines, referents and agent, frame."""
    pt = 72 * cell  # points per cell unit
    w, h = env.W * cell, env.H * cell
    for i in range(1, env.H):
        ax.plot([x0, x0 + w], [y0 + i * cell] * 2, color=GRID_LINE, lw=0.015 * pt, solid_capstyle="butt", zorder=1)
    for j in range(1, env.W):
        ax.plot([x0 + j * cell] * 2, [y0, y0 + h], color=GRID_LINE, lw=0.015 * pt, solid_capstyle="butt", zorder=1)
    draw_prims(ax, env.scene(), x0, y0 + h, cell)
    fw = 0.02 * cell  # frame, inside the grid's edge
    ax.add_patch(Rectangle((x0 + fw / 2, y0 + fw / 2), w - fw, h - fw, fill=False, edgecolor=GRID_FRAME,
                           linewidth=72 * fw, joinstyle="miter", zorder=3))


def brace(ax, p0, p1, depth, lw=0.6):
    """A curly brace from p0 to p1, its tip `depth` off the middle, to the right of the way from p0 to p1 (below a
    brace drawn left to right, left of one drawn top to bottom)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    length = np.linalg.norm(p1 - p0)
    along = (p1 - p0) / length
    across = np.array([along[1], -along[0]])  # `along` turned clockwise
    q, mid = depth / 2, length / 2
    r = min(q, length / 4)  # reach of each curl along the brace
    local = [(0, 0), (0, q), (r, q), (mid - r, q), (mid, q), (mid, depth),
             (mid, q), (mid + r, q), (length - r, q), (length, q), (length, 0)]
    verts = [p0 + t * along + n * across for t, n in local]
    C3, L = MplPath.CURVE3, MplPath.LINETO
    codes = [MplPath.MOVETO, C3, C3, L, C3, C3, C3, C3, L, C3, C3]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor="none", edgecolor=INK, lw=lw, capstyle="round",
                           joinstyle="round"))


def underbrace(ax, x0, x1, y, depth, lw=0.6):
    """A horizontal brace under [x0, x1]: its ends at height y, its tip depth below, at the middle."""
    brace(ax, (x0, y), (x1, y), depth, lw)


def utterance_text(command, refexp):
    return f"“{command} {refexp}.”"


def braced_utterance(ax, cx, y, command, refexp, command_symbol, fontsize):
    """“command refexp.” centred on cx with its baseline at y; under it a brace to command_symbol under the command
    and one to the referring-expression symbol under refexp. Returns the y of the symbols' bottom."""
    full = utterance_text(command, refexp)
    width = lambda s: text_extent(ax, s, fontsize)[0]
    x0 = cx - width(full) / 2
    ax.text(x0, y, full, ha="left", va="baseline", fontsize=fontsize, color=INK)
    spans = [(x0 + width("“"), x0 + width(f"“{command}")),                                  # the command
             (x0 + width(full) - width(f"{refexp}.”"), x0 + width(f"“{command} {refexp}"))]  # the referring expression
    descent = text_extent(ax, "gjpqy", fontsize)[2]
    em = fontsize / 72
    top, depth = y - descent - 0.12 * em, 0.42 * em
    bottom = top
    for (a, b), symbol in zip(spans, [command_symbol, REFEXP_SYMBOL]):
        underbrace(ax, a, b, top, depth)
        t = ax.text((a + b) / 2, top - depth - 0.12 * em, symbol, ha="center", va="top", fontsize=fontsize,
                    color=INK)
        bottom = min(bottom, top - depth - 0.12 * em - text_extent(ax, "c", fontsize)[1])
    return bottom


# ---- panels ---------------------------------------------------------------------------------------------------------
def panel_a(ax):
    """Two tasks side by side: title above each grid, the braced utterance below it. The columns are as wide as
    their widest element (the utterance); the space left is split evenly before, between and after them, so Task 2's
    outline keeps as far from Task 1 as from the next panel (and its letter). Returns
    the artists of each task's column."""
    fs, title_fs = plt.rcParams["font.size"], plt.rcParams["axes.titlesize"]
    side = GRID * CELL
    em = fs / 72
    # top to bottom: title, grid, utterance, braces, symbols; centred in the panel's height
    title_h = text_extent(ax, "Task 1", title_fs)[1]
    gap_title, gap_utt = 0.45 * em, 0.55 * em + text_extent(ax, "Go", fs)[1]
    below = gap_utt + text_extent(ax, "gjpqy", fs)[2] + 0.12 * em + 0.42 * em + 0.12 * em + 1.0 * em
    total = title_h + gap_title + side + below
    grid_y0 = (PANEL_H - total) / 2 + below
    widths = [max(side, text_extent(ax, title, title_fs)[0], text_extent(ax, utterance_text(command, refexp), fs)[0])
              for title, _, command, refexp, _ in TASKS]
    spare = PANEL_W["a"] - sum(widths)
    assert spare > 0, "the two tasks' columns are wider than the panel"
    centres = [spare / 3 + widths[0] / 2, PANEL_W["a"] - spare / 3 - widths[1] / 2]
    columns = []
    for (title, colour_shapes, command, refexp, symbol), cx in zip(TASKS, centres):
        before = set(ax.get_children())
        draw_env(ax, env_for(colour_shapes), cx - side / 2, grid_y0)
        ax.text(cx, grid_y0 + side + gap_title, title, ha="center", va="bottom", fontsize=title_fs, color=INK)
        braced_utterance(ax, cx, grid_y0 - gap_utt, command, refexp, symbol, fs)
        columns.append(drawn_since(ax, before))
    panel_letter(ax, "a")
    return columns


def panel_b(ax):
    """Task 2's state: a row of boxes holding the factors' values, each factor's type above its box (every second
    one a row higher) and the factor X_j below it. Under the factors, a brace under each referent's factors to an
    icon of that referent, and one under the agent's (loc, picked) to the agent. Centred in the panel. Returns the
    state's artists."""
    before = set(ax.get_children())
    fs = plt.rcParams["font.size"]
    type_fs, em = TYPE_FONT * fs, fs / 72
    env, s = state_env(TASKS[STATE_TASK][1])
    n = len(s)
    types = [TYPE_NAMES[t] for t in env.TYPE]
    type_labels = [rf"$\mathcal{{X}}_\mathrm{{{t}}}$" for t in types]
    factor_labels = [rf"$X_{{{j + 1}}}$" for j in range(n)]
    # the factors of each referent (env.REF), then the agent's (REF -1): consecutive runs of the state
    groups = [(e, [j for j in range(n) if env.REF[j] == e]) for e in dict.fromkeys(env.REF.tolist())]
    scene_env = env_for(TASKS[STATE_TASK][1])  # same layout and referent order, drawable (it has sizes)
    assert scene_env.locs == env.locs
    icons = [_agent_prims(0, 0) if e < 0 else scene_env._referent(e, 0, 0) for e, _ in groups]
    icon_bounds = [prims_bounds(p) for p in icons]
    icon_h = max(hi[1] - lo[1] for lo, hi in icon_bounds) * ICON_CELL

    # vertical layout, heights relative to the boxes' bottom edge
    type_ext = [text_extent(ax, t, type_fs) for t in type_labels]
    type_up, type_down = max(h - d for _, h, d in type_ext), max(d for _, _, d in type_ext)  # ink above / below baseline
    row1 = BOX + 0.35 * em + type_down                   # baseline of the type row next to the boxes
    row2 = row1 + type_down + 0.25 * em + type_up        # baseline of the row above it
    factor_y = -0.35 * em - text_extent(ax, r"$X$", fs)[1]
    brace_top = factor_y - text_extent(ax, factor_labels[0], fs)[2] - 0.2 * em
    brace_depth = 0.42 * em                              # as under the utterances
    icon_y = brace_top - brace_depth - 0.2 * em - icon_h / 2   # icons' centre line
    params = rf"$m={len(STATE_PROPERTIES)}$, $k={K}$, $\kappa={len(LOCS)}$"  # kappa: referents, target included
    params_gap = OUTLINE_PAD + 0.3 * em                  # from the state's extent: past the outline, then a gap
    top = row2 + type_up
    bottom = icon_y - icon_h / 2 - params_gap - text_extent(ax, params, fs)[1]  # the whole block, params included
    y0 = (PANEL_H - (top - bottom)) / 2 - bottom         # boxes' bottom edge

    x0 = (PANEL_W["b"] - n * BOX) / 2                    # boxes' left edge
    inset = 0.08 * BOX                                   # braces of neighbouring groups do not touch
    for (e, js), prims, (lo, hi) in zip(groups, icons, icon_bounds):
        a, b = x0 + js[0] * BOX + inset, x0 + (js[-1] + 1) * BOX - inset
        underbrace(ax, a, b, y0 + brace_top, brace_depth)
        mid = (lo + hi) / 2                              # icon's centre, cell units, y down
        draw_prims(ax, prims, (a + b) / 2 - mid[0] * ICON_CELL, y0 + icon_y + mid[1] * ICON_CELL, ICON_CELL)
        if e >= 0:  # the referent-indexing function: the referent's index (1-based, as X_j), in white on it
            text_centred(ax, (a + b) / 2, y0 + icon_y, f"${e + 1}$", INDEX_FONT * fs, color="white", zorder=3)

    ax.add_patch(Rectangle((x0, y0), n * BOX, BOX, fill=False, edgecolor=GRID_FRAME, linewidth=BOX_LW,
                           joinstyle="miter"))
    for j in range(1, n):
        ax.plot([x0 + j * BOX] * 2, [y0, y0 + BOX], color=GRID_FRAME, lw=BOX_LW, solid_capstyle="butt")
    for j, (v, t) in enumerate(zip(s, types)):
        cx = x0 + (j + 0.5) * BOX
        text_centred(ax, cx, y0 + BOX / 2, rf"${v}$", fs, color=INK)
        ax.text(cx, y0 + (row1 if j % 2 == 0 else row2), type_labels[j], ha="center", va="baseline",
                fontsize=type_fs, color=TYPE_COLOURS[t])
        ax.text(cx, y0 + factor_y, factor_labels[j], ha="center", va="baseline", fontsize=fs, color=INK)
    state = drawn_since(ax, before)
    _, y0s, x1s, _ = extent_data(ax, state)
    ax.text(x1s + OUTLINE_PAD, y0s - params_gap, params, ha="right", va="top", fontsize=fs, color=OUTLINE_COLOUR)
    panel_letter(ax, "b")
    return state


def outline_funnel(fig, wide, narrow):
    """A sharp-cornered outline around two groups of artists, `wide` left of `narrow` and taller than it: a
    rectangle around each (OUTLINE_PAD off their extent), joined by straight edges across the gap between them
    (the first TAPER of it), so the outline narrows like a funnel from the one to the other."""
    pad = OUTLINE_PAD
    ax0, ay0, ax1, ay1 = np.add(extent_inches(wide), (-pad, -pad, pad, pad))
    bx0, by0, bx1, by1 = np.add(extent_inches(narrow), (-pad, -pad, pad, pad))
    xt = ax1 + TAPER * (bx0 - ax1)  # where the taper meets the narrow rectangle's height
    verts = [(ax0, ay1), (ax1, ay1), (xt, by1), (bx1, by1), (bx1, by0), (xt, by0), (ax1, ay0), (ax0, ay0)]
    fig.add_artist(Polygon(verts, closed=True, fill=False, edgecolor=OUTLINE_COLOUR, linewidth=OUTLINE_LW,
                           linestyle=OUTLINE_DOTS, capstyle="round", joinstyle="round",
                           transform=fig.dpi_scale_trans))


def panel_c(ax, left=None):
    """Words and features: per property (top to bottom as in the state) its words and their features, one pair per
    row, each centred in its column (Words, Features); right of each property's rows a brace to its factor
    type. Under them the legend, in the outline's grey: u, the set of the target's words, above sigma, the set of
    their features, each line centred under the two columns. The target's rows have a band in that grey across the
    two columns. Centred in the panel, or with its left edge (the bands') at `left`. Returns its artists."""
    before = set(ax.get_children())
    fs = plt.rcParams["font.size"]
    em = fs / 72
    env, _ = state_env(TASKS[STATE_TASK][1])
    m = len(STATE_PROPERTIES)
    words = [[f"“{w}”" for w in PROPERTIES[p][:K]] for p in STATE_PROPERTIES]
    features = [[f"${v}$" for v in feats] for feats in env.code.tolist()]   # code[p, f]: feature of word f of p
    type_labels = [rf"$\mathcal{{X}}_\mathrm{{{t}}}$" for t in TYPE_NAMES[:m]]
    target = TASKS[STATE_TASK][3].split()                                  # the referring expression, one word per property
    target_f = [PROPERTIES[p].index(w) for p, w in zip(STATE_PROPERTIES, target)]
    legend = [r"$u = \{$" + ", ".join(words[p][f] for p, f in enumerate(target_f)) + r"$\}$",
              r"$\sigma = \{" + ", ".join(str(env.code[p, f]) for p, f in enumerate(target_f)) + r"\}$"]
    width = lambda t: text_extent(ax, t, fs)[0]

    # horizontal, from the block's left edge: Vocabulary, Features, then the braces (tips right) and the type labels
    lang_w = max([width(HEADERS[0])] + [width(w) for ws in words for w in ws])
    feat_w = max([width(HEADERS[1])] + [width(f) for fs_ in features for f in fs_])
    lang_x, feat_x = lang_w / 2, lang_w + COL_GAP * em + feat_w / 2   # the columns' centres
    brace_depth, gap = 0.42 * em, 0.35 * em
    brace_x = feat_x + feat_w / 2 + gap                   # the braces' ends; their tips brace_depth right of it
    label_x = brace_x + brace_depth + gap                 # the type labels' left edge
    block_w = label_x + max(width(t) for t in type_labels)
    band_pad = 0.2 * em                                   # the bands, past the two columns on each side
    x0 = (PANEL_W["c"] - block_w) / 2 if left is None else left + band_pad
    table_cx = x0 + (feat_x + feat_w / 2) / 2             # the two columns' centre: the legend's

    # vertical, from the first row's baseline down; a property's rows, then a gap, then the next property's
    pitch = ROW_PITCH * em
    rows_y = [[-(p * K + f) * pitch - p * GROUP_GAP * em for f in range(K)] for p in range(m)]
    header_y = pitch * 1.25
    legend_fs = fs + LEGEND_PLUS
    legend_pitch = ROW_PITCH * legend_fs / 72
    legend_y = [rows_y[-1][-1] - 0.6 * pitch - (1 + i) * legend_pitch for i in range(len(legend))]   # u, sigma under it
    top = header_y + text_extent(ax, HEADERS[0], fs)[1]
    bottom = legend_y[-1] - text_extent(ax, legend[-1], legend_fs)[2]
    dy = (PANEL_H - (top - bottom)) / 2 - bottom
    cap = text_extent(ax, "1", fs)[1]                     # digit height: a row's ink sits on [baseline, + cap]

    for header, x in zip(HEADERS, (lang_x, feat_x)):
        ax.text(x0 + x, dy + header_y, header, ha="center", va="baseline", fontsize=fs, color=INK)
    band_l, band_r = x0 - band_pad, x0 + feat_x + feat_w / 2 + band_pad   # the two columns, short of the braces
    for p in range(m):
        ys = [dy + y for y in rows_y[p]]
        for f in range(K):
            if f == target_f[p]:
                ax.add_patch(Rectangle((band_l, ys[f] + cap / 2 - 0.45 * pitch), band_r - band_l, 0.9 * pitch,
                                       facecolor=OUTLINE_COLOUR, alpha=HIGHLIGHT_ALPHA, edgecolor="none", zorder=0))
            ax.text(x0 + lang_x, ys[f], words[p][f], ha="center", va="baseline", fontsize=fs, color=INK)
            ax.text(x0 + feat_x, ys[f], features[p][f], ha="center", va="baseline", fontsize=fs, color=INK)
        top_ink, bottom_ink = ys[0] + cap + 0.1 * em, ys[-1] - 0.25 * em
        brace(ax, (x0 + brace_x, bottom_ink), (x0 + brace_x, top_ink), brace_depth)
        text_centred(ax, x0 + label_x + width(type_labels[p]) / 2, (top_ink + bottom_ink) / 2, type_labels[p], fs,
                     color=TYPE_COLOURS[TYPE_NAMES[p]])
    for t, y in zip(legend, legend_y):
        ax.text(table_cx, dy + y, t, ha="center", va="baseline", fontsize=legend_fs, color=OUTLINE_COLOUR)
    drawn = drawn_since(ax, before)
    panel_letter(ax, "c")
    return drawn


def compose(letters):
    """The panels side by side, a) left; with a) and b) both in, Task 2's column and its state outlined together,
    and c) (after them) as far from b)'s outline as b)'s state is from Task 2's column. Returns the figure and the
    width to save it at: with a) and c) in, cut right of c) to the margin left of a); else None, its whole width."""
    width = sum(PANEL_W[letter] for letter in letters)
    fig = plt.figure(figsize=(width, PANEL_H))
    drawn, x = {}, 0.0
    for letter in letters:
        ax = panel_axes(fig, letter, (x / width, 0, PANEL_W[letter] / width, 1))
        kw = {}
        if letter == "c" and "ab" in letters:
            # c) starts as far past b)'s outline as b)'s state starts past Task 2's column in a)
            state, column = extent_inches(drawn["b"]), extent_inches(drawn["a"][STATE_TASK])
            kw["left"] = state[2] + OUTLINE_PAD + (state[0] - column[2]) - x
        drawn[letter] = PANELS[letter](ax, **kw)
        x += PANEL_W[letter]
    if "ab" in letters:
        outline_funnel(fig, drawn["a"][STATE_TASK], drawn["b"])
    if letters.startswith("a") and letters.endswith("c"):
        return fig, extent_inches(drawn["c"])[2] + extent_inches(drawn["a"][0])[0]
    return fig, None


PANELS = {"a": panel_a, "b": panel_b, "c": panel_c}


def save(fig, stem, width=None):
    """The figure as png and pdf at its own size, or cut to `width` (inches from its left edge) if given."""
    for suffix in (".png", ".pdf"):
        path = OUT_DIR / f"{stem}{suffix}"
        if width is None:
            ps.save(fig, path, exact_size=True)
        else:
            fig.savefig(path, dpi=ps.DPI, facecolor="white", bbox_inches=Bbox.from_bounds(0, 0, width, PANEL_H))
        print(f"Saved {path}")
    plt.close(fig)
    # ICML rejects PDFs with Type 3 fonts. paperstyle embeds TrueType (pdf.fonttype 42), mathtext included; this
    # guards against anything that would bring Type 3 back (usetex, a changed rcParam). Matplotlib writes font
    # dictionaries uncompressed, so the subtype is plain text in the file.
    if b"/Type3" in (OUT_DIR / f"{stem}.pdf").read_bytes():
        raise SystemExit(f"{stem}.pdf embeds a Type 3 font, which ICML does not accept")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panels", default="".join(PANELS), help="panels to draw, e.g. 'a' or 'ab' (default: all)")
    args = ap.parse_args()
    ps.use(scale=SCALE)
    OUT_DIR.mkdir(exist_ok=True)
    for letter in args.panels:
        fig = plt.figure(figsize=(PANEL_W[letter], PANEL_H))
        PANELS[letter](panel_axes(fig, letter))
        save(fig, f"{FIGURE_NAME}_{letter}")
    if len(args.panels) > 1:
        fig, width = compose(args.panels)
        save(fig, FIGURE_NAME if args.panels == "".join(PANELS) else f"{FIGURE_NAME}_{args.panels}", width)


if __name__ == "__main__":
    main()
