"""Plots of experiments.skill_transfer runs, read from their TensorBoard logs: the number of episodes to the threshold
in each MDP (environment) on its own, total_episodes_to_threshold (its explicit grounding phase included), against the
MDP, on a log scale; one line per run. A run that has not finished yet is drawn as far as it got. The figure is saved
in the folder the runs are taken from.

    python -m plotting.skill_transfer                  # every run of the experiment
    python -m plotting.skill_transfer --dir NAME       # every run under folder NAME, at any depth
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, LogFormatterSciNotation, LogLocator

from plotting import paperstyle as ps
from plotting.result_loader import load_tensorboard, tensorboard_runs, RESULTS_DIR

EXPERIMENT_NAME = "skill_transfer"
TAG = "total_episodes_to_threshold"  # per MDP: its explicit grounding phase and its training, to the threshold
FIGURE_NAME = "episodes_to_threshold"
# (--agent, --transfer) -> legend name and colour (see paperstyle). Their order is the legend's, and the first is drawn
# on top of the others
CONFIGS = {("symmetry-aware", "1"): ("transfer by grounding", ps.GROUNDING),
           ("symmetry-aware", "0"): ("generalisation by relabelling", ps.RELABELLING),
           ("task-conditional-scratch", "0"): ("generalisation by interpolation", ps.INTERPOLATION),
           ("multi-task", "0"): ("no generalisation", ps.NO_GENERALISATION)}


def config(run_args):
    """A run's (agent, transfer), as CONFIGS names it."""
    return run_args.get("agent", ""), run_args.get("transfer", "")


def config_name(run_args):
    agent, transfer = config(run_args)
    return CONFIGS.get((agent, transfer), (f"{agent} (transfer {transfer})", None))[0]


def config_colour(run_args):
    """The configuration's colour; grey (and a note) if CONFIGS has none for it."""
    if config(run_args) not in CONFIGS:
        print(f"no colour for agent {run_args.get('agent')!r} with transfer {run_args.get('transfer')!r} in CONFIGS: "
              f"drawn grey")
        return ps.UNASSIGNED
    return CONFIGS[config(run_args)][1]


def config_order(run_args):
    """Where a run's configuration goes in the legend: CONFIGS' order, then the others."""
    order = list(CONFIGS)
    return order.index(config(run_args)) if config(run_args) in order else len(order)


def per_mdp(scalars):
    """The MDPs a run has finished, and the episodes it took to the threshold in each of them on its own."""
    mdps, totals = scalars[TAG]
    return mdps.astype(int), totals


def finished(scalars, run_args):
    """Whether a run reached the threshold, or gave up, on every one of its --num_envs MDPs."""
    return TAG in scalars and len(scalars[TAG][0]) == int(run_args.get("num_envs", -1))


def style_axes(ax, mdps):
    """The isomorphic environment (MDP) on the horizontal axis, one tick each; episodes on the vertical one, on a log scale (the configurations
    differ by orders of magnitude). Call it once the data is drawn."""
    ax.xaxis.set_major_locator(FixedLocator(sorted(set(mdps))))
    ax.set_xlabel("isomorphic environments")
    ax.set_ylabel("episodes")
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    if np.log10(high / low) < 2:
        # under two decades, powers of ten alone leave one or two labels: label 2 and 5 times them too
        ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        # minor_thresholds inf: label every tick the locator gives (by default, over a decade only powers of ten)
        ax.yaxis.set_major_formatter(LogFormatterSciNotation(labelOnlyBase=False, minor_thresholds=(np.inf, np.inf)))


def save(fig, out_path):
    for path in (out_path, out_path.with_suffix(".pdf")):
        ps.save(fig, path, exact_size=True)
        print(f"Saved {path}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=None,
                    help=f"name of a folder in experiments/results/{EXPERIMENT_NAME} or in its runs folder: its runs "
                         "(at any depth) are plotted and the figure saved in it (default: the experiment folder)")
    args = ap.parse_args()
    experiment_dir = RESULTS_DIR / EXPERIMENT_NAME
    if args.dir is None:
        folder = experiment_dir
    else:
        found = [p for p in (experiment_dir / args.dir, experiment_dir / "runs" / args.dir) if p.is_dir()]
        if not found:
            raise SystemExit(f"no folder {args.dir!r} in {experiment_dir} or in {experiment_dir / 'runs'}")
        if len(found) > 1:
            raise SystemExit(f"{args.dir!r} is a folder in both {experiment_dir} and {experiment_dir / 'runs'}")
        folder = found[0]

    runs = [(run_dir, *load_tensorboard(run_dir)) for run_dir in tensorboard_runs(folder)]  # (folder, scalars, args)
    runs = [run for run in runs if TAG in run[1]]
    if not runs:
        raise SystemExit(f"no run under {folder} has finished an MDP yet")
    runs.sort(key=lambda run: config_order(run[2]))  # stable: runs of one configuration keep their path order
    # legend: the configuration's name; runs that share one are told apart by their seed
    names = [config_name(run_args) for _, _, run_args in runs]
    labels = [f"{n} (seed {run_args.get('seed')})" if names.count(n) > 1 else n for n, (_, _, run_args) in zip(names, runs)]
    for (run_dir, scalars, run_args), label in zip(runs, labels):
        done = len(scalars[TAG][0])
        print(f"{label}: {run_dir.relative_to(folder)}"
              + ("" if finished(scalars, run_args) else f" (unfinished: {done} of {run_args.get('num_envs')} MDPs)"))

    ps.use(scale=0.85)
    # twice as wide as tall, exactly: the labels are fitted inside the figure rather than cropped around
    fig, ax = plt.subplots(figsize=ps.FIG_1COL_WIDE, layout="constrained")
    lines, all_mdps = [], []
    for (_, scalars, run_args), label in zip(runs, labels):
        mdps, totals = per_mdp(scalars)
        lines.append(ax.plot(mdps, totals, marker="o", color=config_colour(run_args), label=label)[0])
        all_mdps.extend(mdps)
    for z, line in enumerate(reversed(lines)):  # the legend's first on top
        line.set_zorder(2 + z / len(lines))
    style_axes(ax, all_mdps)
    ps.place_legend(ax, handles=lines)
    save(fig, folder / f"{FIGURE_NAME}.png")


if __name__ == "__main__":
    main()
