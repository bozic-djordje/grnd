"""Plots of experiments.skill_learning_return runs, read from their TensorBoard logs. One figure per chosen plot and
metric, against the number of training episodes, with dotted lines at task changes and one line per run. The
figures are saved in the folder the runs are taken from.

    python -m plotting.skill_learning_return                     # per-task return of every run of the experiment
    python -m plotting.skill_learning_return --dir NAME          # every run under folder NAME, at any depth
    python -m plotting.skill_learning_return --plots per_task zero_shot random_task --metrics return steps_to_goal
"""
import argparse

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from plotting import paperstyle as ps
from plotting.result_loader import load_tensorboard, tensorboard_runs, RESULTS_DIR

EXPERIMENT_NAME = "generalisation_via_grounding"
# TensorBoard tag prefixes
PLOTS = ["per_task", "zero_shot", "random_task"]
# TensorBoard tag suffix -> axis label
METRICS = {"return": "episode return", "steps_to_goal": "steps to goal"}
# our approach: the symmetry-aware agent (Algorithm 2); it is red and first in the legend
OURS = "symmetry-aware"
# --agent of experiments.skill_learning_return -> legend name; the order fixes the other agents' colours
AGENT_NAMES = {"symmetry-aware": "relabelling agent",
               "multi-task": "naive agent",
               "task-conditional-scratch": "goal-conditioned agent (scratch)",
               "task-conditional-glove": "goal-conditioned agent (GloVe)"}


def thousands(x, _pos):
    """Tick label in thousands: 0, 1K, 2K, ... (and 0.5K and the like between them)."""
    return "0" if x == 0 else f"{x / 1000:g}K"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=None,
                    help=f"name of a folder in experiments/results/{EXPERIMENT_NAME} or in its runs folder: its runs "
                         "(at any depth) are plotted and the figures saved in it (default: the experiment folder)")
    ap.add_argument("--plots", nargs="+", default=["per_task"], choices=PLOTS)
    ap.add_argument("--metrics", nargs="+", default=["return"], choices=list(METRICS))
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
    # colour by agent: ours red, the others brown and salmon; ours first in the legend
    others = [a for a in AGENT_NAMES if a != OURS]
    others += sorted({a.get("agent", "") for _, _, a in runs} - set(others) - {OURS})
    agent_colour = {OURS: ps.OURS, **{a: ps.other(i) for i, a in enumerate(others)}}
    runs.sort(key=lambda run: ([OURS] + others).index(run[2].get("agent", "")))
    # legend: the agent's name; runs that share an agent are told apart by their seed
    names = [AGENT_NAMES.get(run_args.get("agent"), run_args.get("agent", run_dir.name)) for run_dir, _, run_args in runs]
    labels = [f"{n} (seed {run_args.get('seed')})" if names.count(n) > 1 else n for n, (_, _, run_args) in zip(names, runs)]
    for (run_dir, _, _), label in zip(runs, labels):
        print(f"{label}: {run_dir.relative_to(folder)}")

    # task changes, from the first run that logged its setup
    setup = next((scalars for _, scalars, _ in runs if "setup/episodes_per_task" in scalars), None)
    changes = []
    if setup is not None:
        episodes_per_task, n_tasks = int(setup["setup/episodes_per_task"][1][0]), int(setup["setup/n_tasks"][1][0])
        changes = [episodes_per_task * j for j in range(1, n_tasks)]

    ps.use(scale=0.85)
    for plot in args.plots:
        for metric in args.metrics:
            tag = f"{plot}/{metric}"
            if not any(tag in scalars for _, scalars, _ in runs):
                print(f"no {tag} results, no figure")
                continue
            fig, ax = plt.subplots(figsize=ps.FIG_1COL)
            for x in changes:
                ax.axvline(x, color="0.75", linewidth=0.5, linestyle=":", zorder=0)
            for (_, scalars, run_args), label in zip(runs, labels):
                if tag in scalars:
                    steps, values = scalars[tag]
                    ax.plot(steps, values, color=agent_colour[run_args.get("agent", "")],
                            label=label)
            ax.set_xlabel("training episodes")
            ax.xaxis.set_major_formatter(FuncFormatter(thousands))
            ax.set_ylabel(METRICS[metric])
            # below the figure, where it covers no curve
            handles, legend_labels = ax.get_legend_handles_labels()
            fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                       ncol=min(len(legend_labels), 2))

            out_path = folder / f"{plot}_{metric}.png"
            for p in (out_path, out_path.with_suffix(".pdf")):
                ps.save(fig, p)
                print(f"Saved {p}")
            plt.close(fig)


if __name__ == "__main__":
    main()
