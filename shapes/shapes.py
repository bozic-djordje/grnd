"""Shapes: gridworld whose referents are described by properties (factored state space).

Terminology: a *feature* is the int the agent observes (a feature encoding); a *feature name*
is a word (red, square, ...). The agent only sees features; names live here for experiment code.

State s (int64, length D*n_refs + 2, with D = m + 1):
    s[D*e + p]   feature of property p of referent e   (p < m)
    s[D*e + m]   loc of referent e, flat r*W + c
    s[AG]        agent loc (flat), AG = D*n_refs
    s[PK]        picked: PICKED = H*W + 1 iff the agent currently holds a referent, else UNPICKED = H*W
The f-th feature name of property p is encoded as  F0 + feature_base*m*k + p*k + perm_p[f],  F0 = H*W + 2.
Value ranges: loc [0, H*W), picked {H*W, H*W + 1}, property p [F0 + (b*m + p)*k, F0 + (b*m + p + 1)*k):
pairwise disjoint, so a value determines its factor type. feature_base 0 -> perm_p = identity.
Distinct bases give disjoint features (isomorphic envs); loc and picked are the same in all of them.
"""
import time
from functools import partial

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Properties and their feature names (words), ranked. Properties: by how directly they describe a visible object.
# Words: the first 4 are the most common and distinct (k <= 4), the next 4 extend a property to k = 8. Every word
# is unique (intersective grounding needs it) and is a single lowercase GloVe token.
PROPERTIES = {
    "size":         ["small", "medium", "big", "huge", "tiny", "large", "giant", "miniature"],
    "colour":       ["red", "green", "blue", "yellow", "orange", "purple", "pink", "brown"],
    "shape":        ["square", "triangle", "circle", "diamond", "rectangle", "oval", "hexagon", "star"],
    "material":     ["wooden", "metal", "glass", "plastic", "stone", "rubber", "leather", "paper"],
    "pattern":      ["striped", "dotted", "checkered", "floral", "spotted", "plaid", "zigzag", "plain"],
    "texture":      ["smooth", "rough", "fuzzy", "bumpy", "sticky", "silky", "scaly", "prickly"],
    "finish":       ["shiny", "matte", "sparkly", "iridescent", "glossy", "dull", "glittery", "polished"],
    "brightness":   ["dark", "bright", "pale", "vivid", "faded", "neon", "pastel", "glowing"],
    "transparency": ["transparent", "opaque", "translucent", "cloudy", "clear", "frosted", "tinted", "mirrored"],
    "edge":         ["sharp", "blunt", "jagged", "rounded", "pointy", "curved", "angular", "serrated"],
    "age":          ["new", "old", "antique", "futuristic", "ancient", "modern", "vintage", "retro"],
    "condition":    ["clean", "dirty", "broken", "rusty", "dusty", "cracked", "damaged", "pristine"],
    "hardness":     ["soft", "hard", "flexible", "brittle", "rigid", "squishy", "firm", "bendy"],
    "fill":         ["empty", "full", "hollow", "solid", "inflated", "deflated", "stuffed", "padded"],
    "temperature":  ["hot", "cold", "warm", "cool", "icy", "boiling", "lukewarm", "chilly"],
    "moisture":     ["wet", "dry", "damp", "soggy", "moist", "soaked", "dripping", "drenched"],
    "motion":       ["spinning", "rolling", "bouncing", "floating", "wobbling", "sliding", "swinging", "vibrating"],
    "sound":        ["loud", "silent", "squeaky", "buzzing", "quiet", "noisy", "rattling", "humming"],
    "smell":        ["fragrant", "smelly", "musty", "odorless", "scented", "stinky", "perfumed", "aromatic"],
    "taste":        ["sweet", "sour", "salty", "bitter", "spicy", "savory", "bland", "tangy"],
}


def property_names(m):
    """The m properties of an env: shape (the noun of every utterance) and the m - 1 highest-ranked others, in
    rank order (m=1: shape; m=2: size, shape; m=3: size, colour, shape; m=4: ..., shape, material). Past the
    ranked ones, placeholders prt_21, prt_22, ..."""
    others = [p for p in PROPERTIES if p != "shape"][:m - 1]
    named = [p for p in PROPERTIES if p == "shape" or p in others]
    return named + [f"prt_{p + 1}" for p in range(len(named), m)]


ACTIONS = ["left", "right", "up", "down", "pickup", "drop", "noop"]
LEFT, RIGHT, UP, DOWN, PICKUP, DROP, NOOP = range(7)
MOVES = {LEFT: (0, -1), RIGHT: (0, 1), UP: (-1, 0), DOWN: (1, 0)}

# Rendering style and geometry follow deprecated/paperstyle.py. Only the base properties' first
# 4 features are renderable; a referent with any other feature is drawn as a grey circle.
RADIUS = [0.19, 0.25, 0.32, 0.40]                     # small..huge: square half-width, cell units
FACE = ["#bc2a25", "#58a878", "#2b4e91", "#f39e22"]   # red, green, blue, yellow
EDGE = ["#940001", "#0b6c3f", "#002f70", "#a15800"]   # darker outline of the same hue
GREY_FACE, GREY_EDGE = "#c4c4c4", "#747474"
AGENT_FACE, AGENT_EDGE, AGENT_TINT = "#777777", "#000000", "#e8e8e8"
GRID_LINE, GRID_FRAME, WALL = "#d9d9d9", "#2a2a2a", "#555555"
LW = 0.022                                            # outline width, cell units
GLYPHS = "■▲●◆"


def c_goto(s, e, D, m, AG, PK, PICKED):
    """Satisfaction condition go-to: referent e is at the agent's location."""
    return bool(s[D * e + m] == s[AG])


def c_pickup(s, e, D, m, AG, PK, PICKED):
    """Satisfaction condition pick-up: go-to holds and the agent is holding (that) referent."""
    return c_goto(s, e, D, m, AG, PK, PICKED) and bool(s[PK] == PICKED)


def _hex2rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def _ngon(x, y, n, R):
    """Regular n-gon standing on a vertex pointing up (screen coords, y down)."""
    th = np.pi / 2 + 2 * np.pi * np.arange(n) / n
    return np.c_[x + R * np.cos(th), y - R * np.sin(th)]


def _referent_prims(x, y, r, shape=None, colour=None, target=False, lw=LW):
    """Referent centred at (x, y) with size radius r; shape=None -> grey circle. Target -> asterisk."""
    if shape is None:
        prims = [{"circ": [x, y, 1.06 * r], "face": GREY_FACE, "edge": GREY_EDGE, "lw": lw}]
    else:
        y = y + 0.06 * r if shape == 1 else y  # triangle sits slightly low (optical centre)
        geom = [{"pts": np.array([[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]])},
                {"pts": _ngon(x, y, 3, 1.16 * r)},
                {"circ": [x, y, 1.06 * r]},
                {"pts": _ngon(x, y, 4, 1.10 * r)}][shape]
        prims = [{**geom, "face": FACE[colour], "edge": EDGE[colour], "lw": lw}]
    if target:  # six-armed asterisk in agent grey, centred on the referent
        arm, half, pts = 0.36 * r, 0.05 * r, []
        for k in range(6):
            th = np.pi / 2 + k * np.pi / 3
            arm_dir, nrm, mid = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)]), th - np.pi / 6
            pts += [2 * half * np.array([np.cos(mid), np.sin(mid)]), arm * arm_dir - half * nrm, arm * arm_dir + half * nrm]
        prims.append({"pts": np.array(pts) * [1, -1] + [x, y], "face": AGENT_FACE, "edge": AGENT_EDGE,
                      "lw": 0.7 * lw})
    return prims


def _agent_prims(x, y, s=1.0, lw=LW):
    """Achromatic person: head + shoulders (upper half-disc). Body's inscribed circle is at
    (x, y + 0.0575 s) with radius 0.1075 s."""
    th = np.linspace(0, np.pi, 33)
    body = np.c_[x + 0.215 * s * np.cos(th), y + 0.165 * s - 0.215 * s * np.sin(th)]
    return [{"circ": [x, y - 0.150 * s, 0.080 * s], "face": AGENT_FACE, "edge": AGENT_EDGE, "lw": lw},
            {"pts": body, "face": AGENT_FACE, "edge": AGENT_EDGE, "lw": lw}]


def _poly_mask(x, y, pts):
    """Even-odd inside test and distance to the boundary, for pixel centres (x, y)."""
    inside, dist = np.zeros(x.shape, bool), np.full(x.shape, np.inf)
    for (x1, y1), (x2, y2) in zip(pts, np.roll(pts, -1, 0)):
        if y1 != y2:
            inside ^= ((y1 > y) != (y2 > y)) & (x < x1 + (x2 - x1) * (y - y1) / (y2 - y1))
        dx, dy = x2 - x1, y2 - y1
        t = np.clip(((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy + 1e-12), 0, 1)
        dist = np.minimum(dist, np.hypot(x - x1 - t * dx, y - y1 - t * dy))
    return inside, dist


def _raster(prims, H, W, px=64, ss=3):
    """Rasterise scene primitives (cell units, y down) to an (H*px, W*px, 3) uint8 image,
    ss x ss supersampled for anti-aliasing."""
    S = px * ss
    img = np.full((H * S, W * S, 3), 255.0)
    ys, xs = (np.arange(H * S) + 0.5) / S, (np.arange(W * S) + 0.5) / S
    for i in range(1, H):
        img[np.abs(ys - i) <= 0.0075] = _hex2rgb(GRID_LINE)
    for j in range(1, W):
        img[:, np.abs(xs - j) <= 0.0075] = _hex2rgb(GRID_LINE)
    for p in prims:
        h = p["lw"] / 2
        if "circ" in p:
            cx, cy, R = p["circ"]
            (x0, y0), (x1, y1) = (cx - R, cy - R), (cx + R, cy + R)
        else:
            pts = np.asarray(p["pts"], float)
            (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
        i0, i1 = max(int((y0 - h) * S), 0), min(int(np.ceil((y1 + h) * S)) + 1, H * S)
        j0, j1 = max(int((x0 - h) * S), 0), min(int(np.ceil((x1 + h) * S)) + 1, W * S)
        y, x = np.meshgrid(ys[i0:i1], xs[j0:j1], indexing="ij")
        if "circ" in p:
            d = np.hypot(x - cx, y - cy)
            inside, dist = d <= R, np.abs(d - R)
        else:
            inside, dist = _poly_mask(x, y, pts)
        view = img[i0:i1, j0:j1]
        if p["face"]:
            view[inside] = _hex2rgb(p["face"])
        if p["edge"] and h > 0:
            view[dist <= h] = _hex2rgb(p["edge"])
    f = max(1, round(0.02 * S))
    img[:f] = img[-f:] = _hex2rgb(GRID_FRAME)
    img[:, :f] = img[:, -f:] = _hex2rgb(GRID_FRAME)
    return img.reshape(H * px, ss, W * px, ss, 3).mean((1, 3)).round().astype(np.uint8)


class Shapes(gym.Env):
    metadata = {"render_modes": ["human", "ansi", "rgb_array"], "render_fps": 10}

    def __init__(self, m=3, k=4, H=5, W=5, locs=None, start=None, feature_base=0,
                 max_steps=200, on_success="continue", render_mode=None, render_port=8765):
        self.m, self.k, self.H, self.W = m, k, H, W
        # default layout: one referent in each corner, agent in the centre (on 5x5 all referents are 4 moves away)
        self.locs = sorted(locs or [(0, 0), (0, W - 1), (H - 1, 0), (H - 1, W - 1)])  # referents indexed row-first
        self.n_refs, self.start, self.feature_base = len(self.locs), tuple(start or (H // 2, W // 2)), feature_base
        self.max_steps, self.on_success = max_steps, on_success
        self.render_mode, self.render_port, self.viewer = render_mode, render_port, None
        self.outer = self  # env whose meta()/frame() the viewer shows; a wrapper sets itself here
        self.free = np.ones((H, W), bool)  # all free for now; a map matrix would set walls here

        # value ranges, pairwise disjoint: loc [0, H*W), picked {H*W, H*W + 1}, features from F0 up
        self.UNPICKED, self.PICKED, self.F0 = H * W, H * W + 1, H * W + 2

        # feature names (words) and features: code[p, f] = feature of the f-th name of property p
        self.prop_names = property_names(m)
        self.feat_names = [[words[f] if f < len(words) else f"ftr_{p + 1}_{f + 1}" for f in range(k)]
                           for p, words in enumerate(PROPERTIES.get(n, []) for n in self.prop_names)]  # Y_i per property
        rng = np.random.default_rng(feature_base)
        perms = [rng.permutation(k) if feature_base else np.arange(k) for _ in range(m)]
        self.code = np.array([[self.F0 + feature_base * m * k + p * k + perms[p][f] for f in range(k)]
                              for p in range(m)], np.int64)
        self.decode = {int(self.code[p, f]): (p, f) for p in range(m) for f in range(k)}
        self.properties = self.code.tolist()  # features of each property, in feature-name order
        # feature -> all features of its property (itself included), in feature-name order
        self.property_domains = {v: tuple(feats) for feats in self.properties for v in feats}
        self.vocab = [w for names in self.feat_names for w in names]       # vocabulary V
        assert len(set(self.vocab)) == len(self.vocab), "a word names two features"
        self.meaning = {self.feat_names[p][f]: int(self.code[p, f])         # semantic map mu
                        for p in range(m) for f in range(k)}
        self.encoding = {self.prop_names[p]: {self.feat_names[p][f]: int(self.code[p, f])
                                              for f in range(k)} for p in range(m)}

        # factor structure (paper Defs 1-2). Factors X_j are the state dims j.
        self.D = m + 1
        self.AG, self.PK = self.D * self.n_refs, self.D * self.n_refs + 1
        self.T_LOC, self.T_PICK = m, m + 1
        self.type_names = self.prop_names + ["loc", "picked"]
        self.I = list(range(m + 2))                    # factor type labels: properties 0..m-1, loc, picked
        self.E = list(range(self.n_refs))              # referent indices (paper's 1..n, 0-based here)
        self.TYPE = np.array(list(range(self.D)) * self.n_refs + [self.T_LOC, self.T_PICK])  # j -> type label
        self.REF = np.array([e for e in self.E for _ in range(self.D)] + [-1, -1])  # ref tabulated, -1 = bottom
        self.I_ref = [i for i in self.I if (self.REF[self.TYPE == i] >= 0).all()]  # property labels

        lo = [self.F0 + feature_base * m * k + p * k for p in range(m)] + [0]
        self.observation_space = spaces.MultiDiscrete(
            np.array(([k] * m + [H * W]) * self.n_refs + [H * W, 2]),
            start=np.array(lo * self.n_refs + [0, self.UNPICKED]), dtype=np.int64)
        self.action_space = spaces.Discrete(len(ACTIONS))
        # satisfaction conditions c(s, e) -> bool, bound to this layout (small and picklable)
        layout = dict(D=self.D, m=m, AG=self.AG, PK=self.PK, PICKED=self.PICKED)
        self.conditions = {"go-to": partial(c_goto, **layout), "pick-up": partial(c_pickup, **layout)}
        self.c_goto, self.c_pickup = self.conditions["go-to"], self.conditions["pick-up"]

    # ---- referents, specs, goals, words (paper Defs 2.2-2.6) ----
    def ref(self, j):
        """Referent-indexing function: factor X_j -> index of the referent it describes, None = bottom."""
        return int(self.REF[j]) if self.REF[j] >= 0 else None

    def ref_spec(self, e, s=None):
        """spec(e) = (v_{i,e})_{i in I_ref}: the features of referent e. Properties are immutable within an
        episode, so it is read from the current state unless s is given. (gym.Env reserves the name `spec`.)"""
        s = self.s if s is None else s
        return tuple(int(v) for v in s[self.D * e: self.D * e + self.m])

    def in_goal(self, s, sigma, c):
        c = self.conditions[c] if isinstance(c, str) else c
        return any(self.ref_spec(e, s) == tuple(sigma) and c(s, e) for e in self.E)

    def sigma(self, *feats):
        """Property specification from feature names and/or features: env.sigma('big', 'red', 'square')."""
        return tuple(self.meaning[v] if isinstance(v, str) else int(v) for v in feats)

    def feat_name(self, v):
        """Feature -> its name (inverse of the semantic map)."""
        p, f = self.decode[int(v)]
        return self.feat_names[p][f]

    def set_task(self, goal=None, reward_fn=None, success_fn=None):
        """goal=(sigma, cond) -> goal-reaching task. Otherwise arbitrary reward_fn(s, a, s2), success_fn(s2)."""
        self.goal, self.targets = None, []
        if goal is not None:
            sigma, cond = self.sigma(*goal[0]), goal[1]
            self.goal = (sigma, cond)
            reward_fn = lambda s, a, s2: float(self.in_goal(s2, sigma, cond))
            success_fn = lambda s2: self.in_goal(s2, sigma, cond)
            self.targets = [e for e in self.E if self.ref_spec(e) == sigma]
        self.reward_fn = reward_fn or (lambda s, a, s2: 0.0)
        self.success_fn = success_fn

    # ---- gym API ----
    def reset(self, seed=None, options=None):
        """options: referents=(n_refs, m) feature indices (encoding-independent),
        goal=(sigma, cond) or reward_fn / success_fn."""
        super().reset(seed=seed)
        o = options or {}
        feats = o.get("referents")
        feats = self.np_random.integers(self.k, size=(self.n_refs, self.m)) if feats is None else np.asarray(feats)
        s = np.zeros(len(self.TYPE), np.int64)
        for e, (r, c) in enumerate(self.locs):
            s[self.D * e: self.D * e + self.m] = self.code[np.arange(self.m), feats[e]]
            s[self.D * e + self.m] = r * self.W + c
        s[self.AG] = self.start[0] * self.W + self.start[1]
        s[self.PK] = self.UNPICKED
        self.s, self.prev_s = s, s.copy()
        self.t, self.r, self.ret, self.last_action = 0, 0.0, 0.0, None
        self.terminated = self.truncated = False
        self.set_task(o.get("goal"), o.get("reward_fn"), o.get("success_fn"))
        if self.render_mode == "human":
            self.render()
        return s.copy(), self._info()

    def step(self, a):
        a, s = int(a), self.s
        s2, held = s.copy(), self._held(s)
        if a in MOVES:
            r, c = divmod(int(s[self.AG]), self.W)
            r, c = r + MOVES[a][0], c + MOVES[a][1]
            l = r * self.W + c
            if (0 <= r < self.H and 0 <= c < self.W and self.free[r, c]
                    and (held is None or self._ref_at(s, l) is None)):  # can't carry onto a referent
                s2[self.AG] = l
                if held is not None:
                    s2[self.D * held + self.m] = l
        elif a == PICKUP and held is None and self._ref_at(s, s[self.AG]) is not None:
            s2[self.PK] = self.PICKED
        elif a == DROP and held is not None:
            s2[self.PK] = self.UNPICKED
        self.r = float(self.reward_fn(s, a, s2))
        self.prev_s, self.s = s, s2
        self.t, self.ret, self.last_action = self.t + 1, self.ret + self.r, ACTIONS[a]
        self.terminated = bool(self.on_success == "terminate" and self.success_fn and self.success_fn(s2))
        self.truncated = self.t >= self.max_steps
        if self.render_mode == "human":
            self.render()
        return s2.copy(), self.r, self.terminated, self.truncated, self._info()

    def _ref_at(self, s, l):
        hits = np.flatnonzero(s[self.m: self.AG: self.D] == l)
        return int(hits[0]) if len(hits) else None

    def _held(self, s):
        return self._ref_at(s, s[self.AG]) if s[self.PK] == self.PICKED else None

    def _info(self):
        return {"t": self.t, "goal": self.goal, "targets": list(self.targets),
                "conds": {n: [c(self.s, e) for e in self.E] for n, c in self.conditions.items()}}

    # ---- rendering ----
    def render_info(self, e, s=None):
        s = self.s if s is None else s
        pf = [self.decode[v] for v in self.ref_spec(e, s)]
        r, c = divmod(int(s[self.D * e + self.m]), self.W)
        ri = {"e": e, "r": r, "c": c, "target": e in self.targets, "held": self._held(s) == e,
              "grey": self.m < 3 or any(p >= 3 or f >= 4 for p, f in pf)}
        if not ri["grey"]:
            ri.update(size=pf[0][1], colour=pf[1][1], shape=pf[2][1])
        return ri

    def _referent(self, e, x=None, y=None, r=None, lw=LW):
        ri = self.render_info(e)
        x, y = ri["c"] + 0.5 if x is None else x, ri["r"] + 0.5 if y is None else y
        if ri["grey"]:
            return _referent_prims(x, y, r or RADIUS[1], target=ri["target"], lw=lw)
        return _referent_prims(x, y, r or RADIUS[ri["size"]], ri["shape"], ri["colour"], ri["target"], lw)

    def scene(self):
        """Drawing primitives (cell units, y down) shared by rgb_array and the browser viewer."""
        s, prims = self.s, []
        for r, c in zip(*np.nonzero(~self.free)):
            prims.append({"pts": np.array([[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]], float),
                          "face": WALL, "edge": None, "lw": 0})
        ar, ac = divmod(int(s[self.AG]), self.W)
        held = self._held(s)
        under = self._ref_at(s, s[self.AG]) if held is None else None
        if under is not None:  # agent on a referent it doesn't hold: tint the cell, agent in the corner
            prims.append({"pts": np.array([[ac + .02, ar + .02], [ac + .98, ar + .02], [ac + .98, ar + .98],
                                           [ac + .02, ar + .98]]), "face": AGENT_TINT, "edge": None, "lw": 0})
        for e in self.E:
            if e != held:
                prims += self._referent(e)
        if under is None:
            prims += _agent_prims(ac + 0.5, ar + 0.5)
        else:
            prims += _agent_prims(ac + 0.16, ar + 0.8, s=0.45, lw=0.7 * LW)
        if held is not None:  # smaller version of the held referent fills the agent's body
            prims += self._referent(held, ac + 0.5, ar + 0.5 + 0.0575, r=0.085, lw=0.7 * LW)
        return prims

    def render(self):
        if self.render_mode == "ansi":
            return self._ansi()
        if self.render_mode == "rgb_array":
            return _raster(self.scene(), self.H, self.W)
        if self.render_mode == "human":
            if self.viewer is None:
                try:
                    from .viewer import Viewer
                except ImportError:
                    from viewer import Viewer
                self.viewer = Viewer(self.outer, port=self.render_port)
            self.viewer.update(self.outer.frame())
            time.sleep(1 / self.metadata["render_fps"])

    def _ansi(self):
        cells = [[" . "] * self.W for _ in range(self.H)]
        for e in self.E:
            ri = self.render_info(e)
            col = "\x1b[38;2;%d;%d;%dm" % _hex2rgb(GREY_FACE if ri["grey"] else FACE[ri["colour"]])
            body = f"{col} ●\x1b[0m" if ri["grey"] else f"{'SMBH'[ri['size']]}{col}{GLYPHS[ri['shape']]}\x1b[0m"
            cells[ri["r"]][ri["c"]] = body + ("*" if ri["target"] else " ")
        ar, ac = divmod(int(self.s[self.AG]), self.W)
        rows = ["".join(f"[{cells[r][c]}]" if (r, c) == (ar, ac) else f" {cells[r][c]} "
                        for c in range(self.W)) for r in range(self.H)]
        return "\n".join(rows + [f"t={self.t} r={self.r} ret={self.ret} picked={self.value_name(self.PK, self.s[self.PK])} "
                                 f"goal={self.goal_str()}"])

    # ---- viewer payloads (JSON-serialisable) ----
    def goal_str(self):
        if self.goal is None:
            return None
        return f"{self.goal[1]} " + " ".join(self.feat_name(v) for v in self.goal[0])

    def value_name(self, j, v):
        t = self.TYPE[j]
        if t < self.m:
            return self.feat_name(v)
        return str(divmod(int(v), self.W)) if t == self.T_LOC else ("yes" if v == self.PICKED else "no")

    def meta(self):
        return {"H": self.H, "W": self.W, "m": self.m, "k": self.k, "n_refs": self.n_refs,
                "feature_base": self.feature_base, "free": self.free.tolist(),
                "types": [self.type_names[t] for t in self.TYPE], "REF": self.REF.tolist(),
                "is_prop": [bool(t in self.I_ref) for t in self.TYPE],
                "style": {"line": GRID_LINE, "frame": GRID_FRAME}}

    def frame(self):
        s = self.s
        return {"s": s.tolist(), "names": [self.value_name(i, v) for i, v in enumerate(s)],
                "changed": np.flatnonzero(s != self.prev_s).tolist(),
                "refs": [self.render_info(e) for e in self.E],
                "scene": [{**p, "pts": np.round(p["pts"], 4).tolist()} if "pts" in p else p
                          for p in self.scene()],
                "specs": [" ".join(self.feat_name(v) for v in self.ref_spec(e, s)) for e in self.E],
                "conds": [[self.c_goto(s, e), self.c_pickup(s, e)] for e in self.E],
                "conds_changed": [[self.c_goto(s, e) != self.c_goto(self.prev_s, e),
                                   self.c_pickup(s, e) != self.c_pickup(self.prev_s, e)]
                                  for e in self.E],
                "agent": list(divmod(int(s[self.AG]), self.W)), "held": self._held(s),
                "t": self.t, "r": self.r, "ret": self.ret, "action": self.last_action,
                "goal": self.goal_str(), "terminated": self.terminated, "truncated": self.truncated}

    def close(self):
        if self.viewer is not None:
            self.viewer.server.shutdown()
            self.viewer = None


if "Shapes-v0" not in gym.registry:
    gym.register("Shapes-v0", entry_point=Shapes)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Print one Shapes state (interactive play: python shapes/viewer.py)")
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--feature-base", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    env = Shapes(m=args.m, k=args.k, feature_base=args.feature_base, render_mode="ansi")
    env.reset(seed=args.seed)
    print(env.render())
