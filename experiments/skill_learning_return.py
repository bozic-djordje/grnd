import numpy as np
import argparse
import time
import torch
from gymnasium import spaces
from shapes.multitask_shapes import make_multitask_shapes
from agent.agent import MultiTaskAgent
from agent.skills import DQNConfig
from agent.utils import LinearScheduler
from experiments.utils import ExperimentLogger


EXPERIMENT_NAME = "generalisation_via_grounding"
EVAL_EPISODES = 100         # greedy episodes per evaluation of a task
RANDOM_TASKS = 10           # random canonical tasks per random-task evaluation
RANDOM_TASK_EPISODES = 10   # greedy episodes on each of them
# PyTorch threads per run. The default (one per physical core, 24 here) makes concurrent runs fight over the cores;
# 8 lets up to three runs share them.
TORCH_THREADS = 8


def greedy_episode(agent, env, max_steps):
    """One greedy episode on a fresh layout of env's current task (no learning): its discounted return, and the
    number of steps until the first reward (max_steps if there is none)."""
    agent.greedy_mode = True
    obs, _ = env.reset()
    ret, t, steps_to_goal, done = 0.0, 0, None, False
    while not done:
        obs, r, terminated, truncated, _ = env.step(agent.select_action(obs=obs))
        ret += agent.gamma ** t * r
        t += 1
        if r > 0 and steps_to_goal is None:
            steps_to_goal = t
        done = terminated or truncated
    agent.greedy_mode = False
    return ret, (max_steps if steps_to_goal is None else steps_to_goal)


def evaluate(agent, env, episodes, max_steps):
    """Mean return and mean steps to goal over `episodes` greedy episodes on env."""
    returns, steps = zip(*(greedy_episode(agent, env, max_steps) for _ in range(episodes)))
    return float(np.mean(returns)), float(np.mean(steps))


def sample_random_tasks(shapes, rng, n):
    """n referents drawn uniformly from the canonical set (all k^m of them): one random feature per property."""
    return [{int(shapes.code[p, f]) for p, f in enumerate(rng.integers(shapes.k, size=shapes.m))} for _ in range(n)]


def evaluate_task(agent, env, eval_env, random_task_rng, logger, episode, start_of_task, m, k, max_steps, seed):
    """Evaluate env's current task on eval_env (per_task/*); at the start of a task from the second on, also log it
    as zero_shot/* and evaluate random tasks (random_task/*). Everything is logged at step `episode`, the number of
    training episodes so far. Returns (mean return, mean steps to goal) on the current task."""
    while eval_env.task < env.task:  # same strategy order, so eval_env just catches up
        eval_env.next_task()
        eval_env.reset()
    ret, steps = evaluate(agent, eval_env, EVAL_EPISODES, max_steps)
    logger.scalar("per_task/return", ret, episode)
    logger.scalar("per_task/steps_to_goal", steps, episode)
    if start_of_task and env.task > 0:
        logger.scalar("zero_shot/return", ret, episode)
        logger.scalar("zero_shot/steps_to_goal", steps, episode)
        # its strategy only sets the initial task list, which is replaced; the env then plays the random tasks
        # in turn, RANDOM_TASK_EPISODES episodes each
        random_env = make_multitask_shapes(strategy="sufficient", episodes_per_task=RANDOM_TASK_EPISODES,
                                           seed=seed, m=m, k=k, max_steps=max_steps)
        random_env.referents = sample_random_tasks(random_env.unwrapped, random_task_rng, RANDOM_TASKS)
        random_env.unwrapped.np_random = np.random.default_rng(random_task_rng.integers(2**63))
        random_ret, random_steps = evaluate(agent, random_env, RANDOM_TASKS * RANDOM_TASK_EPISODES, max_steps)
        random_env.close()
        logger.scalar("random_task/return", random_ret, episode)
        logger.scalar("random_task/steps_to_goal", random_steps, episode)
    return ret, steps


def main():
    torch.set_num_threads(TORCH_THREADS)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", default="sufficient", choices=["sufficient", "anchored", "canonical"])
    ap.add_argument("--agent", default="symmetry-aware", choices=["symmetry-aware", "multi-task", "task-conditional"])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--m", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=20, help="episode length")
    ap.add_argument("--episodes-per-task", type=int, default=None, help="number of episodes each task is kept")
    ap.add_argument("--seed", type=int, default=0)
    # DQN skill parameters, named as in CleanRL's dqn.py; defaults from DQNConfig
    ap.add_argument("--learning-rate", type=float, default=DQNConfig.lr)
    ap.add_argument("--batch-size", type=int, default=DQNConfig.batch_size)
    ap.add_argument("--train-frequency", type=int, default=DQNConfig.train_frequency,
                    help="environment steps per gradient step")
    ap.add_argument("--target-network-frequency", type=int, default=DQNConfig.target_network_frequency,
                    help="environment steps per target network update")
    ap.add_argument("--evals-per-task", type=int, default=10,
                    help="about how many times each task is evaluated, its start and its end included")
    args = ap.parse_args()
    if args.evals_per_task < 2:
        ap.error("--evals-per-task must be at least 2: the start and the end of each task")

    # every parameter except evals_per_task
    run_name = (f"{args.agent}_{args.strategy}_k_{args.k}_m_{args.m}_max_steps_{args.max_steps}_seed_{args.seed}"
                f"_lr_{args.learning_rate}_batch_{args.batch_size}"
                f"_tr_fr_{args.train_frequency}_target_fr_{args.target_network_frequency}"
                f"_{time.time_ns() // 1_000_000}")
    # Every result goes to TensorBoard, against the number of training episodes played so far; the arguments are
    # logged there as a text table.
    logger = ExperimentLogger(EXPERIMENT_NAME, run_name, args)
    vocab_size = args.m * args.k

    if args.episodes_per_task is None:
        episodes_per_task = args.k ** args.m if args.m <= 8 else args.k ** 8
        episodes_per_task = max(1000, episodes_per_task)
    else:
        episodes_per_task = args.episodes_per_task
    train_env = make_multitask_shapes(strategy=args.strategy, episodes_per_task=None, seed=args.seed, m=args.m, k=args.k, max_steps=args.max_steps)

    rate = episodes_per_task * args.max_steps * 0.8
    epsilon = LinearScheduler(rate=rate, start=0.8, end=0.01)

    # dqn: the network's input is the one-hot encoded state and its output one Q-value per action; in between,
    # two hidden layers as wide as the input.
    hidden_sizes = (spaces.flatdim(train_env.observation_space["state"]), spaces.flatdim(train_env.observation_space["state"]))
    skill_config = DQNConfig(hidden_sizes=hidden_sizes, lr=args.learning_rate, batch_size=args.batch_size,
                             train_frequency=args.train_frequency, target_network_frequency=args.target_network_frequency)
    if args.agent == "symmetry-aware":
        agent = MultiTaskAgent(action_space=train_env.action_space, property_domains=train_env.property_domains, ref=train_env.ref, spec=train_env.ref_spec, epsilon=epsilon, skill_config=skill_config, observation_space=train_env.observation_space)
    elif args.agent == "multi-task":
        agent = MultiTaskAgent(action_space=train_env.action_space, ref=train_env.ref, spec=train_env.ref_spec, epsilon=epsilon, skill_config=skill_config, observation_space=train_env.observation_space)

    obs, _ = train_env.reset(seed=args.seed)

    # GROUNDING PHASE #############################################################################################
    # The agent acts uniformly at random and only grounds language (update_skill=False): no skill
    # is made or updated and nothing is stored. As in referent_recovery_eps, a task is played until its referent is
    # recovered, then the next task starts; here in whole episodes. The epsilon schedule is not touched.
    rng = np.random.default_rng(args.seed)
    grounding_eps_per_ref = []  # episodes each task took until its referent was recovered
    task_episode, recovered, tasks_exhausted = 0, False, False

    while not tasks_exhausted:
        a = rng.integers(train_env.action_space.n)
        obs_nxt, r, terminated, truncated, _ = train_env.step(a)
        recovered |= agent.update(obs, a, obs_nxt, r, terminated, update_skill=False)
        obs = obs_nxt

        if terminated or truncated:
            task_episode += 1
            try:
                if recovered:
                    grounding_eps_per_ref.append(task_episode)
                    task_episode, recovered = 0, False
                    train_env.next_task()
                obs, _ = train_env.reset()
            except StopIteration:
                tasks_exhausted = True

    sm = agent.ground()
    assert sm == train_env.export_meaning_ground_truth()
    print(f"Grounded {len(sm)} words from {len(grounding_eps_per_ref)} referents in {sum(grounding_eps_per_ref)} "
          f"episodes ({np.mean(grounding_eps_per_ref):.2f} per referent). Grounding verified.")
    logger.scalar("grounding/episodes", np.sum(grounding_eps_per_ref), 0)
    logger.scalar("grounding/stopping_time", np.mean(grounding_eps_per_ref), 0)

    # END OF THE GROUNDING PHASE ##################################################################################

    # LEARNING PHASE ##############################################################################################
    # Tasks follow the strategy's order and change every episodes_per_task episodes: env switches them itself in
    # reset() and raises StopIteration after the last one. Epsilon restarts with every task.
    # Evaluations, each a mean over greedy episodes, logged against the number of training episodes so far:
    #   per_task/*     the current task, EVAL_EPISODES episodes: at the start of the task, every eval_interval of its
    #                  episodes, and at its end. At a task change the end of one task and the start of the next share
    #                  the same step.
    #   zero_shot/*    the start-of-task evaluation again, from the second task on (once a skill has been trained)
    #   random_task/*  RANDOM_TASKS tasks drawn from the canonical set, RANDOM_TASK_EPISODES episodes each, at the
    #                  start of every task from the second on
    # Per-task evaluations run on eval_env, a separate env that follows env's task, so that they neither use up the
    # task's episodes nor draw from the training layouts. Each random-task evaluation gets a fresh env of its own.
    train_env = make_multitask_shapes(strategy=args.strategy, episodes_per_task=episodes_per_task, seed=args.seed, m=args.m, k=args.k, max_steps=args.max_steps)
    n_tasks = len(train_env.referents)
    eval_interval = max(1, episodes_per_task // (args.evals_per_task - 1))

    for tag, value in [("setup/episodes_per_task", episodes_per_task), ("setup/n_tasks", n_tasks),
                       ("setup/vocabulary_size", vocab_size), ("setup/eval_interval", eval_interval)]:
        logger.scalar(tag, value, 0)

    eval_env = make_multitask_shapes(strategy=args.strategy, episodes_per_task=None, seed=args.seed, m=args.m, k=args.k, max_steps=args.max_steps)
    eval_env.reset(seed=args.seed + 1)
    random_task_rng = np.random.default_rng((args.seed, 1))
    # what every evaluate_task call shares
    eval_setup = dict(agent=agent, env=train_env, eval_env=eval_env, random_task_rng=random_task_rng, logger=logger,
                      m=args.m, k=args.k, max_steps=args.max_steps, seed=args.seed)

    obs, _ = train_env.reset(seed=args.seed)
    task, episode, task_episode = train_env.task, 0, 0
    start = evaluate_task(episode=episode, start_of_task=True, **eval_setup)
    
    while True:
        a = agent.select_action(obs=obs)
        obs_nxt, r, terminated, truncated, _ = train_env.step(a)
        agent.update(obs, a, obs_nxt, r, terminated)
        obs = obs_nxt

        if terminated or truncated:
            episode += 1
            task_episode += 1
            if task_episode % eval_interval == 0 or task_episode == episodes_per_task:
                # the task's last one is its end-of-task evaluation
                end = evaluate_task(episode=episode, start_of_task=False, **eval_setup)

            try:
                obs, _ = train_env.reset()
            except StopIteration:
                break
            if train_env.task != task:
                print(f"Task {task}: return {start[0]:.2f} -> {end[0]:.2f}, steps to goal {start[1]:.1f} -> {end[1]:.1f}")
                task, task_episode = train_env.task, 0
                agent.reset_epsilon()
                start = evaluate_task(episode=episode, start_of_task=True, **eval_setup)
    print(f"Task {task}: return {start[0]:.2f} -> {end[0]:.2f}, steps to goal {start[1]:.1f} -> {end[1]:.1f}")

    train_env.close()
    eval_env.close()
    logger.close()
    print(f"Logged to {logger.tb_dir}")



if __name__ == "__main__":
    main()
