import numpy as np
import argparse
from datetime import datetime
import torch
from gymnasium import spaces
from shapes.multitask_shapes import make_multitask_shapes
from agent.agent import MultiTaskAgent
from agent.skills import TabularConfig, DQNConfig
from agent.utils import LinearScheduler
from experiments.utils import ExperimentLogger, TORCH_THREADS


EXPERIMENT_NAME = "learning_and_grounding"


def greedy_return(agent, env):
    """Discounted return of one greedy episode on a fresh layout of the current task (no learning)."""
    agent.greedy_mode = True
    obs, _ = env.reset()
    ret, t, done = 0.0, 0, False
    while not done:
        obs, r, terminated, truncated, _ = env.step(agent.select_action(obs=obs))
        ret += agent.gamma ** t * r
        t += 1
        done = terminated or truncated
    agent.greedy_mode = False
    return ret


def main():
    torch.set_num_threads(TORCH_THREADS)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", default="sufficient", choices=["sufficient", "anchored", "canonical"])
    ap.add_argument("--skill", default="tabular", choices=["tabular", "dqn"])
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--kappa", type=int, default=1, help="number of distractors: 1 (2x2 grid) or 3 (3x3 grid)")
    ap.add_argument("--rate", type=int, default=50000)
    ap.add_argument("--max-steps", type=int, default=5, help="episode length")
    ap.add_argument("--threshold", type=float, default=0.9,
                    help="fraction of max_return the mean greedy return must reach before the next task")
    ap.add_argument("--window", type=int, default=20, help="number of recent greedy returns averaged")
    ap.add_argument("--ground", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # Layout: grid size, agent start cell, referent cells (row, col), and actions from the start to any referent
    if args.kappa == 1:
        # 2x2 grid. Referents go on the diagonal the agent is not on,
        # so either one is reachable with a single action from the start cell.
        start = (0, 0)
        size, locs, dist = 2, [(r, c) for r in range(2) for c in range(2) if (r + c) % 2 != sum(start) % 2], 1
    elif args.kappa == 3:
        # 3x3 grid. The agent starts in the centre and the four referents sit in the corners,
        # so every referent is two actions away from the start cell.
        start = (1, 1)
        size, locs, dist = 3, [(0, 0), (0, 2), (2, 0), (2, 2)], 2
    else:
        raise ValueError(f"kappa={args.kappa}: the total number of referents must be either 2 or 4, "
                         f"so kappa must be set to 1 or 3")

    run_name = (f"{args.skill}_{args.strategy}_k_{args.k}_kappa_{args.kappa}_m{args.m}_rate_{args.rate}"
                "_" + datetime.now().strftime("%H_%M_%S_%f")[:-3])  # hh_mm_ss_ms
    logger = ExperimentLogger(EXPERIMENT_NAME, run_name, args)

    experiment_record = {
        "kappa": args.kappa,
        "m": args.m,
        "k": args.k,
        "skill": args.skill
    }
    vocab_size = args.m * args.k

    env = make_multitask_shapes(strategy=args.strategy, episodes_per_task=None, seed=args.seed, m=args.m, k=args.k,
                                H=size, W=size, start=start, locs=locs, max_steps=args.max_steps)

    epsilon = LinearScheduler(rate=args.rate, start=0.99, end=0.0001)
    # dqn: the network's input is the one-hot encoded state and its output one Q-value per action; in between,
    # one hidden layer as wide as the input. The tabular agent ignores observation_space.
    if args.skill == "dqn":
        skill_config = DQNConfig(hidden_sizes=(spaces.flatdim(env.observation_space["state"]),))
    else:
        skill_config = TabularConfig()
    agent = MultiTaskAgent(action_space=env.action_space, ref=env.ref, spec=env.ref_spec, epsilon=epsilon,
                           skill_config=skill_config, observation_space=env.observation_space)
    obs, _ = env.reset(seed=args.seed)

    # The target is dist actions away, so the best episode gets r=0 on the first dist - 1 steps and r=1 on every step after
    max_return = sum(agent.gamma ** t for t in range(dist - 1, args.max_steps))
    # dqn: the first batch_size steps of a task only fill the skill's first batch, so the episodes they span are warm-up
    # and are not counted towards learning the task. The tabular agent learns from its first step: no warm-up.
    task_step = 0
    # episodes of the current task that count towards learning it, and of every learned task
    task_episode = 0
    task_episodes = []
    # warm-up episodes of the current task, and of every learned task
    task_warmup = 0
    warmup_episodes = []
    # greedy returns after each episode of the current task
    eval_returns = []
    # eval_returns of every learned task
    eval_history = {}
    # episodes each task took to reach the threshold
    eps_per_skill = []

    tasks_exhausted = False
    eps_per_ref = []
    recovery_done = set()

    # We are counting episodes, not steps here
    while not tasks_exhausted:
        u = frozenset(obs["utterance"])
        a = agent.select_action(obs=obs)
        obs_nxt, r, terminated, truncated, info = env.step(a)
        task_step += 1

        ref_recovered = agent.update(obs, a, obs_nxt, r, terminated)
        obs = obs_nxt

        if ref_recovered and u not in recovery_done:
            recovery_done.add(u)
            # grounding does not depend on the learner, so it counts every episode, warm-up included
            eps_per_ref.append(task_warmup + task_episode + 1)

        if truncated:
            warmup_steps = agent.skill_library[obs["condition"]][u].batch_size if args.skill == "dqn" else 0
            # info["t"] is this episode's length, so task_step - info["t"] steps of the task came before it
            if task_step - info["t"] < warmup_steps:
                task_warmup += 1
            else:
                task_episode += 1
                eval_returns.append(greedy_return(agent, env))
                logger.scalar(f"eval_return/task_{env.task}", eval_returns[-1], task_episode)

            skill_learned = (len(eval_returns) >= args.window
                             and np.mean(eval_returns[-args.window:]) >= args.threshold * max_return
                             and u in recovery_done)
            try:
                if skill_learned:
                    print(f"Task {env.task} learned in {task_episode} episodes"
                          + (f", after {task_warmup} warm-up episodes." if task_warmup else "."))
                    eps_per_skill.append(task_episode)
                    eval_history[env.task] = eval_returns
                    task_episodes.append(task_episode)
                    warmup_episodes.append(task_warmup)
                    task_step = 0
                    task_episode = 0
                    task_warmup = 0
                    eval_returns = []
                    
                    env.next_task()
                    agent.reset_epsilon()
                
                obs, info = env.reset()
            except StopIteration:
                tasks_exhausted = True
        
    success_str = f"Finished kappa={args.kappa}, m={args.m}, k={args.k}."
    if args.ground:
        sm = agent.ground()
        assert(sm == env.export_meaning_ground_truth())
        success_str += " Grounding verified."
    print(success_str)

    env.close()
    avg_stopping_time = np.average(eps_per_ref)
    experiment_record["vocabulary_size"] = vocab_size
    experiment_record["stopping_time"] = avg_stopping_time
    experiment_record["grounding_episodes"] = np.sum(eps_per_ref)
    experiment_record["learning_episodes"] = np.sum(task_episodes)
    experiment_record["warmup_episodes"] = np.sum(warmup_episodes)

    print(f"Saved {logger.save_json(experiment_record)}")

    

if __name__ == "__main__":
    main()