import argparse
from shapes.multitask_shapes import make_multitask_shapes
from agent.agent import MultiTaskAgent

EXPERIMENT_NAME = "simple_play"
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=200, help="episode length")
    args = ap.parse_args()

    env = make_multitask_shapes(seed=args.seed, max_steps=args.max_steps)
    agent = MultiTaskAgent(action_space=env.action_space, ref=env.ref, spec=env.ref_spec)
    obs, _ = env.reset(seed=args.seed)
    
    episode_return = 0
    episode_steps = 0
    episode_number = 0

    tasks_exhausted = False

    while not tasks_exhausted:
        a = agent.select_action(obs=obs)
        
        obs_nxt, r, terminated, truncated, _ = env.step(a)
        agent.update(obs, a, obs_nxt, r, terminated)
        obs = obs_nxt

        episode_return += r
        episode_steps += 1

        if terminated or truncated:
            try:
                print(f"Episode {episode_number} finished in {episode_steps} with return {episode_return}.")
                if episode_return >= 1:
                    print(f"Episode {episode_number}: Agent reached {obs["utterance"]} in {episode_steps} steps.")
                else:
                    print(f"Episode {episode_number}: Agent did not reach {obs["utterance"]} in {episode_steps} steps.")
                
                episode_return = 0
                episode_steps = 0
                
                obs, _ = env.reset()
                episode_number += 1
            
            except StopIteration:
                tasks_exhausted = True
        
    env.close()

if __name__ == "__main__":
    main()
