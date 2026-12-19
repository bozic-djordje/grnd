"""Mean and confidence band over seeds of experiments.skill_transfer runs, one configuration per folder. Each folder
given holds the runs of one configuration, which differ only in their seed (at any depth, e.g. a sweep's folder); the
folder's name, first letter capitalised, is its label. One figure: the number of episodes to the threshold in each MDP
(environment) on its own, total_episodes_to_threshold (its explicit grounding phase included), against the MDP: each
configuration's mean over its seeds with a band around it. Saved as episodes_to_threshold.png and .pdf in --out.

The band (--band), at each MDP separately, over a configuration's n seeds, s their standard deviation (n - 1 in its
denominator):
    t95  95% Student-t confidence interval of the mean, mean +- t(0.975, n - 1) * s / sqrt(n). Right with few seeds:
         t(0.975, n - 1) is 4.30 for n = 3, 2.78 for n = 5, 2.26 for n = 10 (1.96 for very many).
    se   +-1 standard error, mean +- s / sqrt(n): a 68% interval only when the seeds are many.
The vertical axis is on a log scale, so the band stops at 1 episode (every MDP takes at least one). A configuration
with a single run gets its line and no band.
Unfinished runs (not through every MDP) are left out, and a seed found twice counts once.

Colours and legend names: by configuration (--agent and --transfer), from CONFIGS in plotting/skill_transfer.py
(transfer by grounding blue, relabelling red, interpolation goldenrod). The legend follows CONFIGS' order, the
drawing ON_TOP's (transfer by grounding on top).

    python -m plotting.skill_transfer_seeds RESULTS/transfer RESULTS/relabelling RESULTS/interpolation
    python -m plotting.skill_transfer_seeds DIR... --band se --out OUT
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plotting import paperstyle as ps
from plotting.result_loader import FIGURES_DIR
from plotting.skill_learning_return_seeds import BAND_ALPHA, load_agent, mean_and_band
from plotting.skill_transfer import (FIGURE_NAME, config, config_colour, config_order, config_zorder, finished, per_mdp,
                                     save, style_axes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path,
                    help="one folder per configuration, holding its runs (at any depth); the folder's name is its label")
    ap.add_argument("--band", default="t95", choices=["t95", "se"],
                    help="t95: 95%% Student-t confidence interval of the mean (default); se: +-1 standard error")
    ap.add_argument("--out", type=Path, default=FIGURES_DIR, help="folder for the figure (default: plotting/figures)")
    args = ap.parse_args()
    for folder in args.dirs:
        if not folder.is_dir():
            ap.error(f"no folder {folder}")

    # (label, runs), in the legend's order; runs are (scalars, args) pairs
    configs = sorted(((ps.capitalise(folder.name), load_agent(folder, is_finished=finished)) for folder in args.dirs),
                     key=lambda c: config_order(c[1][0][1]))
    colours = [config_colour(runs[0][1]) for _, runs in configs]
    if len({config(runs[0][1]) for _, runs in configs}) < len(configs):
        print("two folders hold the same configuration (agent and transfer): they share a colour")

    ps.use(scale=0.85)
    args.out.mkdir(parents=True, exist_ok=True)
    # twice as wide as tall, exactly: the labels are fitted inside the figure rather than cropped around
    fig, ax = plt.subplots(figsize=ps.FIG_1COL_WIDE, layout="constrained")
    lines, all_mdps = [], []
    for (label, runs), colour in zip(configs, colours):
        series = [per_mdp(scalars) for scalars, _ in runs]  # (mdps, episodes in each) per seed
        mdps = series[0][0]
        if any(not np.array_equal(seed_mdps, mdps) for seed_mdps, _ in series):
            raise SystemExit(f"{label}: its runs went through different MDPs")
        mean, half = mean_and_band(np.stack([totals for _, totals in series]).astype(float), args.band)
        zorder = config_zorder(runs[0][1])
        ax.fill_between(mdps, np.maximum(mean - half, 1), mean + half, color=colour, alpha=BAND_ALPHA, linewidth=0,
                        zorder=zorder - 0.5)
        lines.append(ax.plot(mdps, mean, marker="o", color=colour, label=label, zorder=zorder)[0])
        all_mdps.extend(mdps)
    style_axes(ax, all_mdps)
    ps.place_legend(ax, handles=lines)
    save(fig, args.out / f"{FIGURE_NAME}.png")


if __name__ == "__main__":
    main()
