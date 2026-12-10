import numpy as np
import argparse
import json
from pathlib import Path
from shapes.multitask_shapes import make_multitask_shapes
from agent.agent import MultiTaskAgent


EXPERIMENT_NAME = "referent_recovery_stopping_time"


def many_locs(n, seed=0):
    """n distinct cells on the smallest square grid that also fits the agent's start cell (0, 0)."""
    W = int(np.ceil(np.sqrt(n + 1)))
    cells = np.random.default_rng(seed).choice(np.arange(1, W * W), n, replace=False)
    return W, [tuple(map(int, divmod(int(i), W))) for i in cells]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", default="sufficient", choices=["sufficient", "anchored", "canonical"])
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--kps", type=int, nargs="+", default=[2, 32, 128, 256])
    ap.add_argument("--ms", type=int, nargs="+", default=[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24])
    ap.add_argument("--ground", type=int, default=1)
    ap.add_argument("--limit_kappa", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    experiment_table = {kappa: [] for kappa in args.kps}
    
    for kappa in args.kps:
        for m in args.ms:
            vocab_size = m * args.k

            canonical_size = args.k ** m
            if args.limit_kappa and canonical_size <= kappa:
                continue
            print(f"Running kappa={kappa}, m={m}, k={args.k}.")

            W, locs = many_locs(n=kappa+1)
            env = make_multitask_shapes(episodes_per_task=None, seed=args.seed, m=m, k=args.k, H=W, W=W, locs=locs)

            agent = MultiTaskAgent(action_space=env.action_space, ref=env.ref, spec=env.ref_spec)
            obs, _ = env.reset(seed=args.seed)

            tasks_exhausted = False
            total_episodes = 0
            ref_episode = 0
            eps_per_ref = []
            
            while not tasks_exhausted:
                a = agent.select_action(obs=obs)
                obs_nxt, r, terminated, _, _ = env.step(a)
                ref_recovered = agent.update(obs, a, obs_nxt, r, terminated)
                obs = obs_nxt
                
                if ref_recovered:
                    eps_per_ref.append(ref_episode)
                    ref_episode = 0
                else:
                    ref_episode += 1
                
                try:
                    if ref_recovered:
                        env.next_task()
                    obs, _ = env.reset()
                    total_episodes += 1
                
                except StopIteration:
                    tasks_exhausted = True

            success_str = f"Finished kappa={kappa}, m={m}, k={args.k}."
            if args.ground:
                sm = agent.ground()
                assert(sm == env.export_meaning_ground_truth())
                success_str += " Grounding verified."
            print(success_str)

            env.close()
            avg_stopping_time = np.average(eps_per_ref)
            experiment_table[kappa].append((vocab_size, avg_stopping_time, total_episodes))

    out_dir = Path(__file__).resolve().parent / "results" / EXPERIMENT_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    kps = "-".join(map(str, args.kps))
    ms = "-".join(map(str, args.ms))
    limited = "limited" if args.limit_kappa else ""
    out_path = out_dir / f"{EXPERIMENT_NAME}_{args.strategy}_{args.k}_{kps}_{ms}_{limited}.json"
    with open(out_path, "w") as f:
        json.dump(experiment_table, f, indent=2)
    print(f"Saved {out_path}")

    

if __name__ == "__main__":
    main()