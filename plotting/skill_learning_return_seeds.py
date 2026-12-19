"""Mean and confidence band over seeds of experiments.skill_learning_return runs, one agent per folder. Each folder
given holds the runs of one agent in one setting, which differ only in their seed (at any depth, e.g. a sweep's folder
for a single configuration); the folder's name, first letter capitalised, is the agent's label. For every chosen plot
and metric, one figure against the number of training episodes: each agent's mean over its seeds with a band around it,
and dotted lines at task changes. Saved as <plot>_<metric>.png and .pdf in --out.

The band (--band), at each evaluation separately (pointwise), over an agent's n seeds, s their standard deviation
(n - 1 in its denominator):
    t95  95% Student-t confidence interval of the mean, mean +- t(0.975, n - 1) * s / sqrt(n). Right with few seeds:
         t(0.975, n - 1) is 4.30 for n = 3, 2.78 for n = 5, 2.26 for n = 10 (1.96 for very many).
    se   +-1 standard error, mean +- s / sqrt(n): a 68% interval only when the seeds are many.
The band stops at 0: both metrics are never negative (rewards are 0 or 1), so the vertical axis starts at 0 too. An
agent with a single run gets its line and no band. Runs are aligned by their order of evaluation, not by step: at
a task change, the end of one task and the start of the next share a step. Unfinished runs are left out, and a seed
found twice counts once.

Colours: by agent type, from AGENT_COLOURS in plotting/skill_learning_return.py (relabelling red, no
generalisation brown, interpolation goldenrod). The symmetry-aware agent is ours: drawn last, on top, and first in
the legend; the others follow in reverse of the order given.

    python -m plotting.skill_learning_return_seeds RESULTS/relabelling RESULTS/naive RESULTS/goal-conditioned
    python -m plotting.skill_learning_return_seeds DIR... --plots per_task random_task --band se --out OUT
    python -m plotting.skill_learning_return_seeds DIR... --plots per_task random_task --side-by-side
"""
import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, MaxNLocator, ScalarFormatter

from plotting import paperstyle as ps
from plotting.result_loader import FIGURES_DIR, finished, load_tensorboard, tensorboard_runs
from plotting.skill_learning_return import AGENT_COLOURS, METRICS, OURS, PLOTS

BAND_ALPHA = 0.2  # the band: the agent's colour, see-through (seaborn's default for confidence bands)
EPISODE_TICK = 4000  # training episodes between ticks, labelled in thousands (4, 8, ...) with a ×10³ multiplier


def t_quantile(p, df):
    """The p-quantile (p > 0.5) of Student's t distribution with df degrees of freedom, from its density integrated
    numerically (no scipy here)."""
    x = np.linspace(0, 100, 400_001)
    log_density = (math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
                   - (df + 1) / 2 * np.log1p(x ** 2 / df))
    density = np.exp(log_density)
    cdf = 0.5 + np.concatenate([[0.0], np.cumsum((density[1:] + density[:-1]) / 2 * np.diff(x))])
    return float(np.interp(p, cdf, x))


def load_agent(folder, is_finished=lambda scalars, run_args: finished(scalars)):
    """The finished runs under `folder` (is_finished(scalars, run_args); by default, skill_learning_return's test), one
    per seed, as (scalars, args) pairs. Exits if they differ in anything but their seed (and the folder they were
    logged in): they must be one agent in one setting."""
    runs, seeds, unfinished, repeated = [], set(), 0, 0
    for run_dir in tensorboard_runs(folder):
        scalars, run_args = load_tensorboard(run_dir)
        if not is_finished(scalars, run_args):
            unfinished += 1
        elif run_args.get("seed") in seeds:
            repeated += 1
        else:
            seeds.add(run_args.get("seed"))
            runs.append((scalars, run_args))
    if not runs:
        raise SystemExit(f"no finished runs under {folder}")
    shared = set.intersection(*(set(run_args) for _, run_args in runs)) - {"seed", "dir"}
    differ = sorted(name for name in shared if len({run_args[name] for _, run_args in runs}) > 1)
    if differ:
        raise SystemExit(f"the runs under {folder} differ in {', '.join(differ)}, not only in their seed")
    left_out = [f"{n} {what}" for n, what in [(unfinished, "unfinished"), (repeated, "repeated seed")] if n]
    print(f"{folder.name}: {runs[0][1].get('agent')}, {len(runs)} seeds ({', '.join(sorted(seeds, key=int))})"
          + (f"; left out: {', '.join(left_out)}" if left_out else ""))
    return runs


def mean_and_band(values, band):
    """Mean over the rows (one per seed) of `values`, and the half-width of the band around it (zero for one seed)."""
    n, mean = len(values), values.mean(axis=0)
    if n < 2:
        return mean, np.zeros_like(mean)
    se = values.std(axis=0, ddof=1) / math.sqrt(n)
    return mean, (t_quantile(0.975, n - 1) if band == "t95" else 1.0) * se


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path,
                    help="one folder per agent, holding its runs (at any depth); the folder's name is its label")
    ap.add_argument("--plots", nargs="+", default=["per_task"], choices=PLOTS)
    ap.add_argument("--metrics", nargs="+", default=["return"], choices=list(METRICS))
    ap.add_argument("--band", default="t95", choices=["t95", "se"],
                    help="t95: 95%% Student-t confidence interval of the mean (default); se: +-1 standard error")
    ap.add_argument("--out", type=Path, default=FIGURES_DIR, help="folder for the figures (default: plotting/figures)")
    ap.add_argument("--side-by-side", action="store_true",
                    help="one figure per metric instead, the text width wide, with the plots side by side in the "
                         "order given as panels (a), (b), ...; saved as <plot>_<plot>..._<metric>.png and .pdf")
    args = ap.parse_args()
    for folder in args.dirs:
        if not folder.is_dir():
            ap.error(f"no folder {folder}")

    agents = [(ps.capitalise(folder.name), load_agent(folder)) for folder in args.dirs]  # (label, runs)
    # colours by agent type; the first symmetry-aware agent is ours
    ours = next((i for i, (_, runs) in enumerate(agents) if runs[0][1].get("agent") == OURS), None)
    others = [i for i in range(len(agents)) if i != ours]
    colours = {}
    for i, (label, runs) in enumerate(agents):
        agent = runs[0][1].get("agent", "")
        if agent not in AGENT_COLOURS:
            print(f"{label}: no colour for agent {agent!r} in AGENT_COLOURS: drawn grey")
        colours[i] = AGENT_COLOURS.get(agent, ps.UNASSIGNED)
    if len(set(colours.values())) < len(colours):
        print("two agents share a colour: they are of the same agent type")
    order = ([ours] if ours is not None else []) + others  # the legend's: ours first
    draw = others + ([ours] if ours is not None else [])    # the drawing's: ours last, on top of the others

    # task changes, from the first agent's setup
    setups = {(scalars["setup/episodes_per_task"][1][0], scalars["setup/n_tasks"][1][0])
              for _, runs in agents for scalars, _ in runs}
    if len(setups) > 1:
        print("the agents differ in episodes per task or number of tasks: the task changes drawn are the first's")
    first = agents[0][1][0][0]
    episodes_per_task, n_tasks = int(first["setup/episodes_per_task"][1][0]), int(first["setup/n_tasks"][1][0])
    changes = [episodes_per_task * j for j in range(1, n_tasks)]

    last_episode = episodes_per_task * n_tasks
    # the legend: ours first, then the others in reverse of the order given
    legend_order = order[:1] + order[:0:-1] if ours is not None else order[::-1]

    def draw_panel(ax, tag, metric):
        """Draw `tag` on `ax`: the task changes, and each agent's band and mean (ours last, on top). Returns the
        legend's handles in legend order, none if there are no results."""
        for x in changes:
            ax.axvline(x, color="0.75", linewidth=0.5, linestyle=":", zorder=0)
        drawn = {}  # agent -> its mean's line
        for i in draw:
            label, runs = agents[i]
            series = [scalars[tag] for scalars, _ in runs if tag in scalars]  # (steps, values) per seed
            if not series:
                print(f"{label}: no {tag} results")
                continue
            steps = series[0][0]
            if any(not np.array_equal(seed_steps, steps) for seed_steps, _ in series):
                raise SystemExit(f"{label}: its runs evaluated {tag} after different numbers of episodes")
            mean, half = mean_and_band(np.stack([values for _, values in series]), args.band)
            ax.fill_between(steps, np.maximum(mean - half, 0), mean + half, color=colours[i], alpha=BAND_ALPHA,
                            linewidth=0)
            drawn[i], = ax.plot(steps, mean, color=colours[i], label=label)
        ax.set_xlabel("Training episodes")
        ax.set_xlim(0, last_episode)  # no margins: the axis starts at 0 and ends with the last episode
        ax.xaxis.set_major_locator(FixedLocator(np.arange(EPISODE_TICK, last_episode + 1, EPISODE_TICK)))
        in_thousands = ScalarFormatter(useMathText=True, useOffset=False)
        in_thousands.set_powerlimits((3, 3))  # 4000 is labelled 4, with the axis multiplier ×10³ at its end
        ax.xaxis.set_major_formatter(in_thousands)
        ax.set_ylabel(METRICS[metric])
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))  # whole-number ticks
        return [drawn[i] for i in legend_order if i in drawn]

    def save(fig, name):
        out_path = args.out / f"{name}.png"
        for path in (out_path, out_path.with_suffix(".pdf")):
            ps.save(fig, path, exact_size=True)
            print(f"Saved {path}")
        plt.close(fig)

    ps.use(scale=0.85)
    args.out.mkdir(parents=True, exist_ok=True)
    for metric in args.metrics:
        if args.side_by_side:
            # the text width, each panel twice as wide as tall
            n = len(args.plots)
            fig, axes = plt.subplots(1, n, figsize=(ps.TEXT_WIDTH, ps.TEXT_WIDTH / n / 2),
                                     layout="constrained", squeeze=False)
            panels = []
            for k, (plot, ax) in enumerate(zip(args.plots, axes[0])):
                handles = draw_panel(ax, f"{plot}/{metric}", metric)
                if not handles:
                    raise SystemExit(f"no {plot}/{metric} results, no figure")
                # in the panel's bottom left corner: level with the left edge of the y label and the x label's foot
                ax.annotate(f"({chr(ord('a') + k)})", xy=(0, 0), xycoords=(ax.yaxis.label, ax.xaxis.label),
                            ha="left", va="bottom")
                panels.append((ax, handles))
            for ax, handles in panels:  # once every panel is drawn, so the layout no longer moves under them
                ps.place_legend(ax, handles=handles)
            save(fig, "_".join(args.plots) + f"_{metric}")
            continue
        for plot in args.plots:
            # twice as wide as tall, exactly: the labels are fitted inside the figure rather than cropped around
            fig, ax = plt.subplots(figsize=ps.FIG_1COL_WIDE, layout="constrained")
            handles = draw_panel(ax, f"{plot}/{metric}", metric)
            if not handles:
                print(f"no {plot}/{metric} results, no figure")
                plt.close(fig)
                continue
            # inside the axes, where it touches no curve
            ps.place_legend(ax, handles=handles)
            save(fig, f"{plot}_{metric}")

if __name__ == "__main__":
    main()
