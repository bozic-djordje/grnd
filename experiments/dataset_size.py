import argparse
import json
from pathlib import Path
from shapes.multitask_shapes import make_multitask_shapes

EXPERIMENT_NAME = "dataset_size"
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", default="sufficient", choices=["sufficient", "anchored", "canonical"])
    ap.add_argument("--ks", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--ms", type=int, nargs="+", default=[4, 16, 64, 256, 1024])
    ap.add_argument("--ground", type=int, default=1)
    args = ap.parse_args()

    vocab_sizes = set()
    for m in args.ms:
        for k in args.ks:
            vocab_sizes.add(k*m)
    vocab_sizes = list(vocab_sizes)

    kw = len(str(max(args.ks)))
    mw = len(str(max(vocab_sizes) // min(args.ks)))

    experiment_table = {k: [] for k in args.ks}
    evaluated = {k: set() for k in args.ks}

    for vocab_size in sorted(vocab_sizes):
        for k in args.ks:
            m = vocab_size // k
            if m == 0 or m in evaluated[k]:
                continue
            evaluated[k].add(m)

            env = make_multitask_shapes(args.strategy, m=m, k=k)
            dataset = env.export_dataset()
            dataset_size = len(dataset)

            if args.ground:
                from agent.agent import intersective_grounding
                sm = intersective_grounding(dataset=dataset)
                assert(sm == env.export_meaning_ground_truth())
                print(f"k={k:>{kw}}, m={m:>{mw}}: Grounding correct!")
            env.close()

            experiment_table[k].append((k*m, dataset_size))
            
    out_dir = Path(__file__).resolve().parent / "results" / EXPERIMENT_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    ks = "-".join(map(str, args.ks))
    ms = "-".join(map(str, args.ms))
    out_path = out_dir / f"{EXPERIMENT_NAME}_{args.strategy}_{ks}_{ms}.json"
    with open(out_path, "w") as f:
        json.dump(experiment_table, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
