"""Sufficient dataset size against vocabulary size, one line per k.
Each dot is an evaluated (vocabulary size, dataset size) point; lines join them.

    python -m plotting.dataset_size                  # newest results file
    python -m plotting.dataset_size --file NAME.json
"""
import argparse

import matplotlib.pyplot as plt

from plotting import paperstyle as ps
from plotting.result_loader import load, FIGURES_DIR

EXPERIMENT_NAME = "dataset_size"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=None, help=f"results file in experiments/results/{EXPERIMENT_NAME}/")
    args = ap.parse_args()

    # {k: [(vocab_size, dataset_size), ...]}
    lines, path = load(EXPERIMENT_NAME, args.file)
    print(f"Plotting {path}")

    ps.use(scale=0.85)
    fig, ax = plt.subplots(figsize=ps.FIG_1COL)
    for i, k in enumerate(sorted(lines, key=int)):
        x, y = zip(*sorted(map(tuple, lines[k])))
        ax.plot(x, y, marker="o", color=ps.colour(i), label=f"$k = {k}$")
    ps.log2_axis(ax, "x")
    ax.set_xlabel("vocabulary size")
    ax.set_ylabel("sufficient dataset size")
    ax.legend(loc="upper left")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / f"{path.stem}.png"     # named after the results file
    for p in (out_path, out_path.with_suffix(".pdf")):
        ps.save(fig, p)
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
