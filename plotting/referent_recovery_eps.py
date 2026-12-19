"""Average stopping time (episodes per referent) against vocabulary size,
one line per kappa.  Each dot is an evaluated point; lines join them.

    python -m plotting.referent_recovery_eps                  # newest results file
    python -m plotting.referent_recovery_eps --file NAME.json
"""
import argparse

import matplotlib.pyplot as plt

from plotting import paperstyle as ps
from plotting.result_loader import load, FIGURES_DIR

EXPERIMENT_NAME = "referent_recovery_stopping_time"
# one colour per kappa, in increasing kappa: dark blues and purples, used by no other plot and far from grounding's
# blue. Every pair stays apart with normal and with colour-blind vision (worst protan/deutan pair: navy and
# darkslateblue, which come first and last).
KAPPA_COLOURS = ["navy", "mediumpurple", "darkviolet", "darkslateblue"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=None, help=f"results file in experiments/results/{EXPERIMENT_NAME}/")
    args = ap.parse_args()

    # {kappa: [(vocab_size, avg_stopping_time, total_episodes), ...]}
    table, path = load(EXPERIMENT_NAME, args.file)
    print(f"Plotting {path}")
    lines = {kappa: sorted((p[0], p[1]) for p in pts) for kappa, pts in table.items()}

    # every line starts at the smallest vocabulary size that all kappas share
    shared = set.intersection(*({v for v, _ in pts} for pts in lines.values()))
    if not shared:
        raise ValueError(f"no vocabulary size is shared by all kappas in {path.name}")
    start = min(shared)
    lines = {kappa: [(v, s) for v, s in pts if v >= start] for kappa, pts in lines.items()}

    ps.use(scale=0.85)
    fig, ax = plt.subplots(figsize=ps.FIG_1COL)
    for i, kappa in enumerate(sorted(lines, key=int)):
        x, y = zip(*lines[kappa])
        ax.plot(x, y, marker="o", color=KAPPA_COLOURS[i % len(KAPPA_COLOURS)], label=rf"$\kappa = {kappa}$")
    ps.step_axis(ax, [v for pts in lines.values() for v, _ in pts], "x")
    ax.set_xlabel("Vocabulary size")
    ax.set_ylabel("Episodes")
    ax.legend(loc="upper right")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / f"{path.stem}.png"     # named after the results file
    for p in (out_path, out_path.with_suffix(".pdf")):
        ps.save(fig, p)
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
