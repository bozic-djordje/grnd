"""Grounding episodes and each skill type's learning episodes against vocabulary size,
on one log-scale axis.  Each results file is one run (one skill type, one vocabulary
size); every file in the folder whose kappa and k match goes into the plot.
Grounding is taken from the tabular runs, or from the first skill type found when
there are none.

    python -m plotting.skill_learning_eps --kappa 3 --k 2
    python -m plotting.skill_learning_eps --kappa 3 --k 2 --dir NAME      # experiments/results/learning_and_grounding/NAME
    python -m plotting.skill_learning_eps --kappa 3 --k 2 --m 2 3 4       # only these m
    python -m plotting.skill_learning_eps --kappa 3 --k 2 --skill dqn     # only these skill types
"""
import argparse

import matplotlib.pyplot as plt

from plotting import paperstyle as ps
from plotting.result_loader import load_all, RESULTS_DIR, FIGURES_DIR

EXPERIMENT_NAME = "learning_and_grounding"
# known skill types, in plotting order, and their colours: grounding is blue, learning skills are shades of brown
SKILLS = ["tabular", "dqn"]
SKILL_COLOURS = {"tabular": ps.TABULAR_SKILL, "dqn": ps.DQN_SKILL}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kappa", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--m", type=int, nargs="+", default=None, help="only these m (default: every m found)")
    ap.add_argument("--skill", nargs="+", default=None, help="only these skill types (default: every one found)")
    ap.add_argument("--dir", default=None,
                    help=f"name of a folder inside experiments/results/{EXPERIMENT_NAME} "
                         f"(default: that folder itself)")
    args = ap.parse_args()

    folder = RESULTS_DIR / EXPERIMENT_NAME
    if args.dir is not None:
        folder = folder / args.dir
        if not folder.is_dir():
            raise SystemExit(f"no folder {args.dir!r} in {RESULTS_DIR / EXPERIMENT_NAME}")

    # runs from before the skill option have no "skill" key; they were all tabular
    records = [(r, p) for r, p in load_all(folder)
               if isinstance(r, dict) and r.get("kappa") == args.kappa and r.get("k") == args.k
               and (args.m is None or r.get("m") in args.m)
               and (args.skill is None or r.get("skill", "tabular") in args.skill)]
    if not records:
        raise SystemExit(f"no results with kappa={args.kappa}, k={args.k} in {folder}")

    # one run per skill type and vocabulary size: two such runs (e.g. different rates)
    # are different experiments, so they are not silently mixed into one line
    runs = {}  # skill type -> vocabulary size -> (record, path)
    for r, p in records:
        skill, v = r.get("skill", "tabular"), r["vocabulary_size"]
        if v in runs.setdefault(skill, {}):
            raise SystemExit(f"two {skill} results for vocabulary size {v}:\n  {runs[skill][v][1].name}\n  {p.name}\n"
                             f"pass --dir with a folder holding one run per skill type and vocabulary size")
        runs[skill][v] = (r, p)
    skills = [s for s in SKILLS if s in runs] + sorted(s for s in runs if s not in SKILLS)
    vocab = sorted({v for s in skills for v in runs[s]})
    ground_skill = skills[0]  # tabular whenever there are tabular runs

    print(f"Plotting {len(records)} runs from {folder}; grounding from {ground_skill}")
    print(f"{'vocab':>6}" + "".join(f" {s + ' ground':>14} {s + ' learn':>14}" for s in skills))
    for v in vocab:
        cells = [runs[s][v][0] if v in runs[s] else None for s in skills]
        print(f"{v:>6}" + "".join(f" {'-':>14} {'-':>14}" if r is None else
                                  f" {r['grounding_episodes']:>14} {r['learning_episodes']:>14}" for r in cells))

    ps.use(scale=0.85)
    fig, ax = plt.subplots(figsize=ps.FIG_1COL)
    for s in skills:
        if s not in SKILL_COLOURS:
            print(f"no colour for skill type {s!r} in SKILL_COLOURS: drawn grey")
        x = sorted(runs[s])
        ax.plot(x, [runs[s][v][0]["learning_episodes"] for v in x], marker="o",
                color=SKILL_COLOURS.get(s, ps.UNASSIGNED), label=f"learning {s} skills")
    # grounding (ours) is drawn last, on top of the others, and listed first in the legend
    x = sorted(runs[ground_skill])
    ours, = ax.plot(x, [runs[ground_skill][v][0]["grounding_episodes"] for v in x], marker="o", color=ps.GROUNDING,
                    label="grounding")
    ax.set_yscale("log")
    ps.step_axis(ax, vocab, "x")
    ax.set_xlabel("vocabulary size")
    ax.set_ylabel("episodes")
    ps.place_legend(ax, handles=[ours] + [line for line in ax.get_lines() if line is not ours])

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    # learning_and_grounding[_<dir>]_k_<k>_kappa_<kappa>[_m_<ms>][_skill_<skills>]
    name = folder.relative_to(RESULTS_DIR).as_posix().replace("/", "_") + f"_k_{args.k}_kappa_{args.kappa}"
    if args.m:
        name += "_m_" + "-".join(map(str, sorted(args.m)))
    if args.skill:
        name += "_skill_" + "-".join(skills)
    out_path = FIGURES_DIR / f"{name}.png"
    for p in (out_path, out_path.with_suffix(".pdf")):
        ps.save(fig, p)
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
