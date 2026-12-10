"""Grounding episodes and learning episodes against vocabulary size, on one
log-scale axis.  Each results file is one run (one vocabulary size); every
file in the folder whose kappa and k match goes into the plot.

    python -m plotting.skill_learning_eps --kappa 3 --k 2
    python -m plotting.skill_learning_eps --kappa 3 --k 2 --dir NAME   # experiments/results/learning_and_grounding/NAME
    python -m plotting.skill_learning_eps --kappa 3 --k 2 --m 2 3 4    # only these m
"""
import argparse

import matplotlib.pyplot as plt

from plotting import paperstyle as ps
from plotting.result_loader import load_all, RESULTS_DIR, FIGURES_DIR

EXPERIMENT_NAME = "learning_and_grounding"
SERIES = [("grounding_episodes", "grounding"), ("learning_episodes", "learning")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kappa", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--m", type=int, nargs="+", default=None, help="only these m (default: every m found)")
    ap.add_argument("--dir", default=None,
                    help=f"name of a folder inside experiments/results/{EXPERIMENT_NAME} "
                         f"(default: that folder itself)")
    args = ap.parse_args()

    folder = RESULTS_DIR / EXPERIMENT_NAME
    if args.dir is not None:
        folder = folder / args.dir
        if not folder.is_dir():
            raise SystemExit(f"no folder {args.dir!r} in {RESULTS_DIR / EXPERIMENT_NAME}")

    records = [(r, p) for r, p in load_all(folder)
               if isinstance(r, dict) and r.get("kappa") == args.kappa and r.get("k") == args.k
               and (args.m is None or r.get("m") in args.m)]
    if not records:
        raise SystemExit(f"no results with kappa={args.kappa}, k={args.k} in {folder}")

    # one run per vocabulary size: two runs of the same size (e.g. different rates)
    # are different experiments, so they are not silently mixed into one line
    by_vocab = {}
    for r, p in records:
        v = r["vocabulary_size"]
        if v in by_vocab:
            raise SystemExit(f"two results for vocabulary size {v}:\n  {by_vocab[v][1].name}\n  {p.name}\n"
                             f"pass --dir with a folder holding one run per vocabulary size")
        by_vocab[v] = (r, p)
    rows = [by_vocab[v][0] for v in sorted(by_vocab)]

    print(f"Plotting {len(rows)} runs from {folder}")
    print(f"{'vocab':>6} {'stopping':>9} {'grounding':>10} {'learning':>10}")
    for r in rows:
        print(f"{r['vocabulary_size']:>6} {r['stopping_time']:>9.3f} "
              f"{r['grounding_episodes']:>10} {r['learning_episodes']:>10}")

    ps.use(scale=0.85)
    fig, ax = plt.subplots(figsize=ps.FIG_1COL)
    x = [r["vocabulary_size"] for r in rows]
    for i, (key, label) in enumerate(SERIES):
        ax.plot(x, [r[key] for r in rows], marker="o", color=ps.colour(i), label=label)
    ax.set_yscale("log")
    ps.step_axis(ax, x, "x")
    ax.set_xlabel("vocabulary size")
    ax.set_ylabel("episodes")
    ax.legend(loc="upper left")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    # learning_and_grounding[_<dir>]_k_<k>_kappa_<kappa>[_m_<ms>]
    name = folder.relative_to(RESULTS_DIR).as_posix().replace("/", "_") + f"_k_{args.k}_kappa_{args.kappa}"
    if args.m:
        name += "_m_" + "-".join(map(str, sorted(args.m)))
    out_path = FIGURES_DIR / f"{name}.png"
    for p in (out_path, out_path.with_suffix(".pdf")):
        ps.save(fig, p)
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
