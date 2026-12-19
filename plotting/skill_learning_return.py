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
METRICS = {"return": "Return", "steps_to_goal": "Steps to goal"}
# our approach: the symmetry-aware agent (Algorithm 2); it is red and first in the legend
OURS = "symmetry-aware"
# --agent of experiments.skill_learning_return -> legend name; the order fixes the other agents' colours
# --agent -> colour: the agent type says what is plotted (generalisation plots); see paperstyle
AGENT_COLOURS = {"symmetry-aware": ps.RELABELLING,
                 "multi-task": ps.NO_GENERALISATION,
                 "task-conditional-scratch": ps.INTERPOLATION}
AGENT_NAMES = {"symmetry-aware": "Relabelling agent",
               "multi-task": "Naive agent",
               "task-conditional-scratch": "Goal-conditioned agent (scratch)",
               "task-conditional-glove": "Goal-conditioned agent (GloVe)"}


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
    # colour by agent type (AGENT_COLOURS); ours first in the legend
    others = [a for a in AGENT_NAMES if a != OURS]
    others += sorted({a.get("agent", "") for _, _, a in runs} - set(others) - {OURS})
    for agent in sorted({a.get("agent", "") for _, _, a in runs} - set(AGENT_COLOURS)):
        print(f"no colour for agent {agent!r} in AGENT_COLOURS: drawn grey")
    runs.sort(key=lambda run: ([OURS] + others).index(run[2].get("agent", "")))
    # legend: the agent's name; runs that share an agent are told apart by their seed
    names = [ps.capitalise(AGENT_NAMES.get(run_args.get("agent"), run_args.get("agent", run_dir.name)))
             for run_dir, _, run_args in runs]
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
            drawn = {}  # index in runs -> its line
            for k in sorted(range(len(runs)), key=lambda k: runs[k][2].get("agent", "") == OURS):  # ours last: on top
                _, scalars, run_args = runs[k]
                if tag in scalars:
                    steps, values = scalars[tag]
                    drawn[k], = ax.plot(steps, values, color=AGENT_COLOURS.get(run_args.get("agent", ""), ps.UNASSIGNED), label=labels[k])
            ax.set_xlabel("Training episodes")
            ax.xaxis.set_major_formatter(FuncFormatter(thousands))
            ax.set_ylabel(METRICS[metric])
            # below the figure, where it covers no curve
            handles = [drawn[k] for k in sorted(drawn)]  # in the order of runs: ours first
            fig.legend(handles, [h.get_label() for h in handles], loc="upper center", bbox_to_anchor=(0.5, 0.0),
                       ncol=min(len(handles), 2))

            out_path = folder / f"{plot}_{metric}.png"
            for p in (out_path, out_path.with_suffix(".pdf")):
                ps.save(fig, p)
                print(f"Saved {p}")
            plt.close(fig)


if __name__ == "__main__":
    main()
