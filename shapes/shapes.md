# Shapes

Shapes is a gridworld with a factored state space, intended for studying language grounding. The agent
navigates among referents, each described by a set of properties (size, colour, shape, and optionally
further ones), and can go to a referent or pick it up. `MultitaskShapes` poses a sequence of goal-reaching
tasks over this environment and provides the agent with an utterance that names the target referent.

The code requires gymnasium (version 1.0 or later) and numpy.

| File | Contents |
|---|---|
| `shapes.py` | `Shapes` env: state encoding, dynamics, satisfaction conditions, goals, rendering |
| `multitask_shapes.py` | `MultitaskShapes` wrapper: task sequence, utterances |
| `sampling_strategies.py` | sufficient and anchored sets from the paper (do not modify); canonical set |
| `viewer.py` | interactive browser viewer, also used by `render_mode="human"` |

## Table of Symbols

`env` denotes a `Shapes` instance. Referent indices are 0-based in code (1-based in the paper).

| Symbol | Code | Description |
|---|---|---|
| feature | int in `s` | encoding of a property value; observable by the agent |
| feature name | str, e.g. `"red"` | word naming a feature; not observable by the agent |
| $s$, $X_1, \dots, X_n$ | `s`, `s[j]` | state vector; factor $X_j$ = entry `s[j]` |
| $\mathcal I$ | `env.I` | factor type labels: properties, loc, picked; names in `env.type_names` |
| type of $X_j$ | `env.TYPE[j]` | type label per factor |
| $\mathcal E$ | `env.E` | referent indices `[0, …, n_refs − 1]` |
| $\mathrm{ref}$ | `env.ref(j)` | referent described by $X_j$, `None` = $\bot$; tabulated in `env.REF` (−1 = $\bot$) |
| $\mathcal I_{\mathrm{ref}}$ | `env.I_ref` | property labels; loc and picked are not properties |
| $\mathrm{Dom}(\mathcal X_i)$, $i \in \mathcal I_{\mathrm{ref}}$ | `env.properties[i]` | features of property $i$, in feature-name order |
| domain of a feature | `env.property_domains[v]` | all features of $v$'s property, $v$ included; also on `MultitaskShapes` |
| $X_i^e(s)$ | `s[env.D*e + i]` | $i < m$: property, $i = m$: loc; agent loc `s[env.AG]` |
| $\mathrm{spec}(e)$ | `env.ref_spec(e, s=None)` | features of referent $e$; current state by default (immutability); `spec` is reserved by gym |
| $Y_i$ | `env.feat_names[i]` | feature names of property $i$ |
| $\mathcal V$ | `env.vocab` | vocabulary; identical across isomorphic envs |
| $\mu$ | `env.meaning[w]` | word → feature; inverse `env.feat_name(v)` |
| $c(s, e)$ | `env.conditions[name]` | `"go-to"`, `"pick-up"`; picklable callables; also `env.c_goto`, `env.c_pickup` |
| condition id | `obs["condition"]` | `MultitaskShapes`, `cond_access="id"`: the condition's name, e.g. `"go-to"` |
| $\sigma$ | tuple of features | one feature per property; `env.sigma("big", "red", "square")` |
| $g(\sigma, c)$ | `env.in_goal(s, sigma, c)` | some referent with spec $\sigma$ satisfies $c$ in $s$ |
| $r_g$ | `options={"goal": (sigma, c)}` | goal-reaching reward $\mathbb 1[s' \in g]$, set at `reset` |
| $\mathcal R$ | `options={"reward_fn": f}` | arbitrary reward `f(s, a, s')`, optional `success_fn(s')` |
| multi-task MDP | `MultitaskShapes` | sequence of tasks (target referent, condition) |
| $u$ | `obs["utterance"]` | target's feature names, tuple in random order (a set) |
| sufficient set | `make_sufficient_set(env.properties)` | ordered list of referents (sets of features) |
| anchored set | `make_anchored_set(env.properties)` | ordered list of referents |
| canonical set | `make_canonical_set(env.properties)` | all $k^m$ referents, product order |
| dataset | `MultitaskShapes.export_dataset()` | `[(features, words)]` of the strategy's set, both as sets |
| ground-truth $\mu$ | `MultitaskShapes.export_meaning_ground_truth()` | `{word: feature}` over $\mathcal V$; format of `intersective_agent` output |

## State Space and Encoding

A state is an integer vector whose entries are grouped by referent. Referent $e$ occupies the $D = m + 1$
consecutive entries starting at index $De$: the first $m$ hold its features, one per property in the
order size, colour, shape and any further properties, and the last holds its location. A location
$(r, c)$ is flattened to the single integer $rW + c$. The final two entries describe no referent: entry
$AG = D \cdot n_{\mathrm{refs}}$ holds the agent's location, and entry $PK = AG + 1$ is the picked flag.
The picked flag takes the value $HW + 1$ while the agent holds a referent and $HW$ otherwise. With the
default three properties and four referents, the state therefore has $4 \cdot 4 + 2 = 18$ entries.

Each feature name is encoded as a feature as follows. The $f$-th feature name of property $p$ (both
counted from zero) is encoded as

$$v = F_0 + b\,m\,k + p\,k + \mathrm{perm}_p(f), \qquad F_0 = HW + 2,$$

where $k$ is the number of features per property, $b$ is the `feature_base`, and $\mathrm{perm}_p$ is a
permutation of $\{0, \dots, k-1\}$ drawn from a random generator seeded with $b$. For $b = 0$ every
$\mathrm{perm}_p$ is the identity, so that with $m = 3$, $k = 4$ and the 5 × 5 grid the sizes are encoded
as 27–30, the colours as 31–34 and the shapes as 35–38. Since every property occupies its own block of $k$
values, no two properties share a feature; consequently the sets $Y_i$ are disjoint, and a set of
features can always be assigned back to its properties. The full table of encodings is `env.code[p, f]`,
and `env.encoding` presents the same table indexed by names.

The value ranges of all factor types are pairwise disjoint: locations occupy $[0, HW)$, the picked flag
$\{HW, HW + 1\}$, and the features start at $F_0$. A single value therefore determines the type of the
factor it belongs to, without reference to its position in the state.

Environments that share $m$, $k$ and the grid but differ in $b$ are isomorphic. They have identical
dynamics, rewards and feature names, but their features occupy disjoint ranges
$[F_0 + bmk, F_0 + (b+1)mk)$ and are permuted within each property, whereas locations and the picked flag
are encoded identically in all of them. An agent moved from one such environment to another therefore
observes entirely new features while receiving the same utterances.

The grid is 5 × 5 by default. Four referents are spawned in its corners, (0, 0), (0, 4), (4, 0) and
(4, 4), and are indexed by the row-first order of these cells, while the agent always starts in the centre
cell (2, 2), so that every referent is four moves away from the start. For other grid sizes the default
layout is likewise one referent per corner and the agent at $(\lfloor H/2 \rfloor, \lfloor W/2 \rfloor)$;
`locs` and `start` override it. Cells stay fixed for the lifetime of the environment. At every reset the features of each referent
are sampled uniformly and independently, which amounts to sampling with replacement from all $k^m$
referents, so that duplicate referents may occur. Features do not change within an episode, that is, referents are immutable. Properties and their feature names are
taken from a ranked list of 20 properties with 8 words each (`PROPERTIES` in `shapes.py`): size, colour, shape,
material, pattern, texture, finish, brightness, transparency, edge, age, condition, hardness, fill, temperature,
moisture, motion, sound, smell, taste. The $m$ properties are always shape, the noun of every utterance, and the
$m - 1$ highest-ranked others, in rank order: $m = 1$ gives shape, $m = 2$ size and shape, $m = 3$ size, colour
and shape, $m = 4$ adds material, and so on. Property $p$ takes the first $k$ words of its list. Every word is
unique and is a single lowercase GloVe token. When $m > 20$ the additional properties are named `prt_21`,
`prt_22`, …, and when $k > 8$, or for a `prt_*` property, the missing feature names are placeholders of the form
`ftr_{p}_{f}`, both indices counted from 1. Only size, colour and shape with their first four features have a
visual form, so any referent that carries another feature, and every referent when $m < 3$, is drawn as a
grey circle.

## Actions and Dynamics

The agent has seven actions, which are shared by all tasks: 0 left, 1 right, 2 up, 3 down, 4 pickup,
5 drop and 6 noop. A move that would leave the grid has no effect. The agent may walk over referents as
long as it holds none. While it holds a referent, that referent's location follows the agent, and a move
onto a cell occupied by another referent is blocked. As a result, no cell ever contains more than one
referent, and the held referent is always the one located at the agent's position. Pickup succeeds only
on a referent's cell when the agent holds nothing, and drop succeeds only while the agent holds a
referent; in all other cases both actions have no effect.

An episode is truncated after `max_steps` steps, 200 by default. If `on_success="terminate"`, the episode
also terminates as soon as the task's success test holds. By default the episode continues instead, so
that a goal-reaching reward is received on every step on which the goal holds.

## Usage

A single environment is created and given a goal-reaching task as follows. Both classes are also
registered with gym, as `"Shapes-v0"` and `"MultitaskShapes-v0"`, and can be created with `gym.make`.

```python
from shapes.shapes import Shapes

env = Shapes(m=3, k=4, feature_base=0)
s, info = env.reset(seed=0, options={"goal": (("big", "red", "square"), "pick-up")})
s, r, terminated, truncated, info = env.step(4)
```

`MultitaskShapes` selects the target referent and the condition itself, places the target in every
layout, and adds the utterance to the observation. By default (`cond_access="id"`), the agent also
observes the name of the active satisfaction condition, such as `"go-to"`, which serves as its unique
identifier, but it cannot evaluate the condition. With `cond_access="callable"`, the name is withheld,
and the agent instead receives the active condition as a callable in `info["condition"]`, which it can
evaluate on any state without being told which condition it is. The state is the `Shapes` state in
both modes.

```python
from shapes.multitask_shapes import MultitaskShapes

env = MultitaskShapes(Shapes(), strategy="sufficient", episodes_per_task=100, cond="go-to")
obs, info = env.reset()   # obs = {"state": s, "utterance": ("red", "square", "small"), "condition": "go-to"}
env.next_task()           # the next task begins at the next reset

env = MultitaskShapes(Shapes(), cond_access="callable")
obs, info = env.reset()
holds = info["condition"](obs["state"], 0)
```

With vector environments, `AsyncVectorEnv` must be created with `shared_memory=False`, because shared
memory silently corrupts string observations; `SyncVectorEnv` requires no change.

## Viewer

The viewer runs on the remote machine and serves a web page on `127.0.0.1` only; it transmits small JSON
frames rather than images. To open it from a laptop, the port is forwarded with
`ssh -L 8765:localhost:8765 <remote>` (VS Code Remote-SSH does this automatically), after which the URL
printed by the script is opened in a browser. If the port is in use, the viewer chooses the next free one
and prints it.

```bash
python shapes/viewer.py                                     # multitask: sufficient set, 10 episodes per task, go-to
python shapes/viewer.py --strategy anchored --cond random   # anchored set, condition redrawn per task
python shapes/viewer.py --episodes-per-task 0               # tasks change only on the t key
python shapes/viewer.py --m 10 --k 10 --feature-base 1      # extended and re-encoded environment
python shapes/viewer.py --env shapes --goal pick-up         # plain Shapes with a demonstration goal
```

The arrow keys move the agent, and `p`, `d`, `n`, `r` and `t` perform pickup, drop, noop, reset and a
switch to the next task, respectively. The page shows the grid, followed by a status block with the
step, reward, task, utterance (both as a set and as the agent observes it) and the condition as the
agent observes it, and a table of both satisfaction conditions for every referent. The table on the right lists every factor with its type,
referent, feature name and feature. Entries that changed on the last step are highlighted in yellow. An
environment created with `render_mode="human"` opens the same page in view-only mode, which is useful
during training and evaluation; rendering is then limited to `render_fps` (10) frames per second.

## Reference: `Shapes`

`Shapes(m=3, k=4, H=5, W=5, locs=None, start=None, feature_base=0, max_steps=200, on_success="continue", render_mode=None, render_port=8765)`

`gymnasium.Env`. `locs`: spawn cells (default: the four corners); `start`: agent's start cell (default: centre `(H//2, W//2)`); `on_success`: `"continue"` | `"terminate"`;
`render_mode`: `None` | `"human"` | `"ansi"` | `"rgb_array"`.

### Attributes

| Attribute | Description |
|---|---|
| `m`, `k`, `H`, `W` | #properties, #features per property, grid size |
| `locs`, `n_refs`, `start` | spawn cells (row-first), #referents, agent start cell |
| `feature_base`, `max_steps`, `on_success` | constructor arguments |
| `prop_names` | property names, e.g. `["size", "colour", "shape"]` |
| `feat_names` | feature names per property ($Y_i$) |
| `code` | `(m, k)` array: feature of the $f$-th name of property $p$ |
| `decode` | feature → $(p, f)$ |
| `properties` | features per property, in feature-name order ($\mathrm{Dom}(\mathcal X_i)$) |
| `property_domains` | feature → tuple of all features of its property (itself included), built from `properties` |
| `vocab` | vocabulary $\mathcal V$, ordered by property |
| `meaning` | semantic map $\mu$: word → feature |
| `encoding` | property name → {feature name → feature} |
| `D`, `AG`, `PK` | entries per referent, index of agent loc, index of picked flag |
| `UNPICKED`, `PICKED`, `F0` | picked-flag values $HW$, $HW + 1$; first feature value $HW + 2$ |
| `T_LOC`, `T_PICK` | type labels of loc and picked |
| `I`, `I_ref`, `type_names` | factor type labels, property labels, type names |
| `E` | referent indices |
| `TYPE`, `REF` | per factor: type label, referent (−1 = $\bot$) |
| `conditions`, `c_goto`, `c_pickup` | satisfaction conditions |
| `observation_space` | `MultiDiscrete`, exact range per factor |
| `action_space` | `Discrete(7)` |
| `metadata` | render modes, `render_fps` |
| `render_mode`, `render_port`, `viewer` | render settings; viewer created on first human render |
| `outer` | env whose `meta()` / `frame()` the viewer shows; set by wrappers |
| `free` | `(H, W)` traversable mask; all `True` for now |
| `s`, `prev_s` | current state, state before last step |
| `t`, `r`, `ret`, `last_action` | step count, last reward, return, last action name |
| `terminated`, `truncated` | outcome of last step |
| `goal`, `targets` | goal $(\sigma, c)$ or `None`; referents matching $\sigma$ |
| `reward_fn`, `success_fn` | current task |
| `np_random` | random generator (gym), seeded by `reset(seed=...)` |

### Methods

| Method | Description |
|---|---|
| `ref(j)` | $\mathrm{ref}(X_j)$; `None` = $\bot$ |
| `ref_spec(e, s=None)` | $\mathrm{spec}(e)$ from `s` or the current state |
| `in_goal(s, sigma, c)` | $s \in g(\sigma, c)$; `c` is a name or callable |
| `sigma(*feats)` | property specification from names and/or features |
| `feat_name(v)` | feature → name ($\mu^{-1}$) |
| `set_task(goal=None, reward_fn=None, success_fn=None)` | goal $(\sigma, c)$ → goal-reaching reward, success test, targets; else given functions; no args → reward 0 |
| `reset(seed=None, options=None)` | → `(s, info)`; options `referents` (`(n_refs, m)` feature indices, encoding-independent), `goal`, `reward_fn`, `success_fn` |
| `step(a)` | → `(s, r, terminated, truncated, info)`; info: `t`, `goal`, `targets`, `conds` |
| `render()` | `"ansi"` → str, `"rgb_array"` → RGB array, `"human"` → updates viewer |
| `scene()` | drawing primitives (cell units) for rgb and browser rendering |
| `render_info(e, s=None)` | cell, target, held, and size/colour/shape indices or grey flag |
| `meta()`, `frame()` | viewer payloads: static info, current frame |
| `goal_str()` | goal as text, e.g. `"pick-up big red square"` |
| `value_name(j, v)` | readable value `v` of factor $X_j$ |
| `close()` | stops the viewer |
| `_ref_at(s, l)`, `_held(s)` | referent at loc `l`; held referent |
| `_info()`, `_ansi()`, `_referent(...)` | info dict; text rendering; primitives of one referent |

Module-level: `c_goto(s, e, D, m, AG, PK, PICKED)`, `c_pickup(...)` (unbound conditions); `property_names(m)`
(the env's $m$ properties); constants `ACTIONS`, `PROPERTIES` (ranked property → its 8 ranked words).

## Reference: `MultitaskShapes`

`MultitaskShapes(env, strategy="sufficient", episodes_per_task=100, cond="go-to", cond_access="id", seed=None)`

`gymnasium.Wrapper` around `Shapes`. `strategy`: `"sufficient"` | `"anchored"` | `"canonical"` (all $k^m$
referents); tasks follow the set's order. `episodes_per_task`: N → switch every N episodes; `None` → only via
`next_task()`. `cond`: fixed condition name | `"random"` (redrawn with each new referent). `cond_access`:
`"id"` → condition name (unique id) observed as a string in `obs["condition"]`, not invokable |
`"callable"` → no `obs["condition"]`, callable in `info["condition"]`. `seed`: random conditions only; layouts use the wrapped env's generator.
`make_multitask_shapes(strategy, episodes_per_task, cond, cond_access, seed, **shapes_kwargs)` builds both in one call
(entry point of `"MultitaskShapes-v0"`). The strategies come from `sampling_strategies.py` (`make_sufficient_set`, `make_anchored_set`, `make_canonical_set`).

### Attributes

| Attribute | Description |
|---|---|
| `strategy`, `episodes_per_task`, `cond_mode`, `cond_access` | constructor arguments |
| `rng` | generator for random conditions |
| `referents` | the strategy's referents in task order (sets of features) |
| `property_domains` | `Shapes.property_domains`, exposed so agents can take `env.property_domains` |
| `task`, `episode_in_task` | current task index, episodes started in it |
| `referent` | target spec $\sigma$ (one feature per property) |
| `cond_name` | active condition name |
| `utterance` | target's feature names (set) |
| `agent_utterance` | same words in the order shown to the agent this episode |
| `observation_space` | `Dict(state=<Shapes space>, utterance=Tuple(m × Text), condition=Text)`; `condition` only with `cond_access="id"` |
| `env`, `unwrapped` | wrapped env, innermost `Shapes` |

Ground truth (`referent`, `cond_name`, `unwrapped.targets`) is kept out of `info` on purpose, since it
would reveal the meaning of the utterance.

### Methods

| Method | Description |
|---|---|
| `reset(seed=None, options=None)` | → `(obs, info)`; advances the task if requested (`next_task()` or option `next_task=True`) or the task's episodes are used up; places target at a random spawn cell, others random; shuffles utterance; `StopIteration` when the strategy is exhausted |
| `step(a)` | → `(obs, r, terminated, truncated, info)`; obs `{"state", "utterance"}` + `condition` (name) with `cond_access="id"`; info `t`, `task`, `episode_in_task`, `utterance` + `condition` (callable) with `cond_access="callable"` |
| `next_task()` | switch at next reset; `StopIteration` if no referents left |
| `ref(j)`, `ref_spec(e, s=None)` | pass-throughs to `Shapes.ref` / `Shapes.ref_spec`, so agents can take `env.ref`, `env.ref_spec` |
| `export_dataset()` | → `list[tuple[set, set]]`: (spec features, utterance words) per referent of the strategy, in task order |
| `export_meaning_ground_truth()` | → `dict[str, int]`: ground-truth $\mu$, word → feature, for all of `vocab` (format of `intersective_agent` output) |
| `meta()`, `frame()` | `Shapes` viewer payloads + strategy, task/episode counters, condition (also as the agent sees it), utterance |
| `_new_task()` | draws next referent and condition, builds utterance |
| `_obs(s)`, `_info()` | observation, info dict |

`python shapes/multitask_shapes.py --strategy anchored --cond random` prints a strategy's task sequence.
