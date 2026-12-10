"""Grounding episodes and each agent's learning episodes against vocabulary size,
on one log-scale axis.  Each results file is one run (one agent, one vocabulary
size); every file in the folder whose kappa and k match goes into the plot.
Grounding is taken from the tabular runs, or from the first agent found when
there are none.

    python -m plotting.skill_learning_eps --kappa 3 --k 2
    python -m plotting.skill_learning_eps --kappa 3 --k 2 --dir NAME      # experiments/results/learning_and_grounding/NAME
    python -m plotting.skill_learning_eps --kappa 3 --k 2 --m 2 3 4       # only these m
    python -m plotting.skill_learning_eps --kappa 3 --k 2 --agent dqn     # only these agents
"""
import argparse

import matplotlib.pyplot as plt

from plotting import paperstyle as ps
from plotting.result_loader import load_all, RESULTS_DIR, FIGURES_DIR

EXPERIMENT_NAME = "learning_and_grounding"
# known agents in plotting order; this fixes their colours (grounding takes the first colour)
AGENTS = ["tabular", "dqn"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kappa", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--m", type=int, nargs="+", default=None, help="only these m (default: every m found)")
    ap.add_argument("--agent", nargs="+", default=None, help="only these agents (default: every agent found)")
    ap.add_argument("--dir", default=None,
                    help=f"name of a folder inside experiments/results/{EXPERIMENT_NAME} "
                         f"(default: that folder itself)")
    args = ap.parse_args()

    folder = RESULTS_DIR / EXPERIMENT_NAME
    if args.dir is not None:
        folder = folder / args.dir
        if not folder.is_dir():
            raise SystemExit(f"no folder {args.dir!r} in {RESULTS_DIR / EXPERIMENT_NAME}")

    # runs from before the agent option have no "agent" key; they were all tabular
    records = [(r, p) for r, p in load_all(folder)
               if isinstance(r, dict) and r.get("kappa") == args.kappa and r.get("k") == args.k
               and (args.m is None or r.get("m") in args.m)
               and (args.agent is None or r.get("agent", "tabular") in args.agent)]
    if not records:
        raise SystemExit(f"no results with kappa={args.kappa}, k={args.k} in {folder}")

    # one run per agent and vocabulary size: two such runs (e.g. different rates)
    # are different experiments, so they are not silently mixed into one line
    runs = {}  # agent -> vocabulary size -> (record, path)
    for r, p in records:
        agent, v = r.get("agent", "tabular"), r["vocabulary_size"]
        if v in runs.setdefault(agent, {}):
            raise SystemExit(f"two {agent} results for vocabulary size {v}:\n  {runs[agent][v][1].name}\n  {p.name}\n"
                             f"pass --dir with a folder holding one run per agent and vocabulary size")
        runs[agent][v] = (r, p)
    agents = [a for a in AGENTS if a in runs] + sorted(a for a in runs if a not in AGENTS)
    vocab = sorted({v for a in agents for v in runs[a]})
    ground_agent = agents[0]  # tabular whenever there are tabular runs

    print(f"Plotting {len(records)} runs from {folder}; grounding from {ground_agent}")
    print(f"{'vocab':>6}" + "".join(f" {a + ' ground':>14} {a + ' learn':>14}" for a in agents))
    for v in vocab:
        cells = [runs[a][v][0] if v in runs[a] else None for a in agents]
        print(f"{v:>6}" + "".join(f" {'-':>14} {'-':>14}" if r is None else
                                  f" {r['grounding_episodes']:>14} {r['learning_episodes']:>14}" for r in cells))

    ps.use(scale=0.85)
    fig, ax = plt.subplots(figsize=ps.FIG_1COL)
    x = sorted(runs[ground_agent])
    ax.plot(x, [runs[ground_agent][v][0]["grounding_episodes"] for v in x], marker="o", color=ps.colour(0),
            label="grounding")
    order = AGENTS + sorted(a for a in runs if a not in AGENTS)  # colour is fixed by agent, not by what is plotted
    for a in agents:
        x = sorted(runs[a])
        ax.plot(x, [runs[a][v][0]["learning_episodes"] for v in x], marker="o", color=ps.colour(1 + order.index(a)),
                label=f"learning {a} skills")
    ax.set_yscale("log")
    ps.step_axis(ax, vocab, "x")
    ax.set_xlabel("vocabulary size")
    ax.set_ylabel("episodes")
    ps.place_legend(ax)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    # learning_and_grounding[_<dir>]_k_<k>_kappa_<kappa>[_m_<ms>][_agent_<agents>]
    name = folder.relative_to(RESULTS_DIR).as_posix().replace("/", "_") + f"_k_{args.k}_kappa_{args.kappa}"
    if args.m:
        name += "_m_" + "-".join(map(str, sorted(args.m)))
    if args.agent:
        name += "_agent_" + "-".join(agents)
    out_path = FIGURES_DIR / f"{name}.png"
    for p in (out_path, out_path.with_suffix(".pdf")):
        ps.save(fig, p)
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
