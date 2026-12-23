"""Mean and confidence band over the tasks of experiments.skill_learning_return runs, one run per agent: where
plotting.skill_learning_return_seeds takes one sample per seed, this takes one per task, the learning curve of that
task's skill (per_task/<metric> during the task, against the training episodes on the task). Each folder given holds
one finished run (at any depth); the folder's name, first letter capitalised, is the agent's label. For every chosen
metric, one figure: each agent's mean over its tasks with a band around it, computed as in
plotting.skill_learning_return_seeds (--band). Saved as per_task_mean_task_<metric>.png and .pdf in --out
(default: plotting/figures).

What the band is depends on the agent. A multi-task agent learns each task with a skill of its own, trained on that
task only, with its own network, replay buffer, optimiser and initialisation seed (with --skill-init transfer, a copy
of a different, independently learned skill): its tasks' curves are independent. They are also identically
distributed, as Shapes' tasks are the same up to relabelling features (distractors are uniform over each property's
features, and a network's initial weights favour no input unit). The band is then a confidence interval for the
learning curve of one skill, as seeds of one task would give it. A symmetry-aware agent learns all the tasks with one
skill: its first task's curve starts from scratch, the others from where the one before left it. They are neither
independent nor identically distributed, and the band only shows how they spread around their mean.

Colours: a run with --skill-init transfer is blue, the colour of grounding (TRANSFER_COLOUR); any other by its agent
type, as in plotting.skill_learning_return_seeds. Agents of the same colour are told apart by line style, in the order
given. The first agent given is first in the legend and drawn on top.

    python -m plotting.skill_learning_return_tasks RESULTS/transfer RESULTS/fresh
    python -m plotting.skill_learning_return_tasks DIR... --metric steps_to_goal --band se --out OUT
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from plotting import paperstyle as ps
from plotting.result_loader import FIGURES_DIR
from plotting.skill_learning_return import AGENT_COLOURS, METRICS
from plotting.skill_learning_return_seeds import BAND_ALPHA, load_agent, mean_and_band

TRANSFER_COLOUR = ps.GROUNDING  # runs whose new skills start from another condition's (--skill-init transfer)
LINESTYLES = ["-", "--", ":", "-."]  # the first, second, ... agent given of one colour


def task_curves(scalars, tag):
    """The run's `tag` series cut into one learning curve per task: (training episodes on the task, the values with
    one row per task). Every task is evaluated at the same points of it, its start and its end included, so the
    series is n_tasks equal pieces (the end of one task and the start of the next share a step)."""
    steps, values = scalars[tag]
    episodes_per_task = int(scalars["setup/episodes_per_task"][1][0])
    n_tasks = int(scalars["setup/n_tasks"][1][0])
    if len(steps) % n_tasks:
        raise SystemExit(f"{tag}: {len(steps)} evaluations do not split into {n_tasks} tasks")
    episodes = steps.reshape(n_tasks, -1) - episodes_per_task * np.arange(n_tasks)[:, None]
    if (episodes != episodes[0]).any():
        raise SystemExit(f"{tag}: the tasks were not all evaluated at the same points of them")
    return episodes[0], values.reshape(n_tasks, -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path,
                    help="one folder per agent, holding its one run (at any depth); the folder's name is its label")
    ap.add_argument("--metric", "--metrics", dest="metrics", nargs="+", default=["return"], choices=list(METRICS),
                    help="the metric(s) to plot, one figure each (default: return)")
    ap.add_argument("--band", default="t95", choices=["t95", "se"],
                    help="t95: 95%% Student-t confidence interval of the mean (default); se: +-1 standard error")
    ap.add_argument("--out", type=Path, default=FIGURES_DIR, help="folder for the figures (default: plotting/figures)")
    args = ap.parse_args()

    agents = []  # (label, scalars, colour, line style), in the order given
    of_colour = {}  # colour -> agents of it so far
    for folder in args.dirs:
        if not folder.is_dir():
            ap.error(f"no folder {folder}")
        runs = load_agent(folder)
        if len(runs) > 1:
            ap.error(f"{folder} holds {len(runs)} finished runs: one per folder")
        scalars, run_args = runs[0]
        agent = run_args.get("agent", "")
        if run_args.get("skill_init") == "transfer":
            colour = TRANSFER_COLOUR
        else:
            if agent not in AGENT_COLOURS:
                print(f"{folder.name}: no colour for agent {agent!r} in AGENT_COLOURS: drawn grey")
            colour = AGENT_COLOURS.get(agent, ps.UNASSIGNED)
        style = LINESTYLES[of_colour.get(colour, 0) % len(LINESTYLES)]
        of_colour[colour] = of_colour.get(colour, 0) + 1
        agents.append((ps.capitalise(folder.name), scalars, colour, style))

    ps.use(scale=0.85)
    args.out.mkdir(parents=True, exist_ok=True)
    for metric in args.metrics:
        tag = f"per_task/{metric}"
        fig, ax = plt.subplots(figsize=ps.FIG_1COL_WIDE, layout="constrained")
        handles, last_episode = [], 0
        for label, scalars, colour, style in reversed(agents):  # the first given drawn last, on top
            episodes, curves = task_curves(scalars, tag)
            mean, half = mean_and_band(curves, args.band)
            ax.fill_between(episodes, np.maximum(mean - half, 0), mean + half, color=colour, alpha=BAND_ALPHA,
                            linewidth=0)
            line, = ax.plot(episodes, mean, color=colour, linestyle=style, label=label)
            handles.insert(0, line)
            last_episode = max(last_episode, episodes[-1])
            print(f"{label}: {tag} over {len(curves)} tasks, {len(episodes)} evaluations each")
        ax.set_xlabel("Training episodes")
        ax.set_xlim(0, last_episode)
        ax.set_ylabel(METRICS[metric])
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))  # whole-number ticks
        ps.place_legend(ax, handles=handles)
        out_path = args.out / f"per_task_mean_task_{metric}.png"
        for path in (out_path, out_path.with_suffix(".pdf")):
            ps.save(fig, path, exact_size=True)
            print(f"Saved {path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
