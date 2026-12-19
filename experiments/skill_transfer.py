import numpy as np
import argparse
from datetime import datetime
import torch
from gymnasium import spaces
from shapes.multitask_shapes import make_multitask_shapes
from agent.agent import MultiTaskAgent, MultiEnvAgent, TaskConditionalAgent
from agent.language import load_word_vectors, BagOfWords
from agent.skills import DQNConfig
from agent.utils import LinearScheduler
from experiments.utils import ExperimentLogger, TORCH_THREADS


EXPERIMENT_NAME = "skill_transfer"
AGENTS = ["symmetry-aware", "multi-task", "task-conditional-scratch", "task-conditional-glove"]
GROUNDING_AGENTS = {"symmetry-aware", "multi-task"}  # MultiTaskAgents: they ground language explicitly
EVAL_EPISODES = 5       # greedy episodes per evaluation, each on a fresh layout (different distractors)
EVAL_INTERVAL = 5       # training episodes between two evaluations of a task
MAX_TASKS = 256         # most canonical tasks (k^m) per environment the script accepts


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


def evaluate(agent, env, max_steps):
    """Mean return and mean steps to goal over EVAL_EPISODES greedy episodes on env's current task."""
    returns, steps = zip(*(greedy_episode(agent, env, max_steps) for _ in range(EVAL_EPISODES)))
    return float(np.mean(returns)), float(np.mean(steps))


def grounding_phase(agent, env, seed, env_id, logger):
    """Explicit grounding: random play, each of env's tasks kept until the agent has recovered its referent, then the
    agent grounds language. Uses up env's tasks. Returns the number of episodes it took."""
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    grounding_eps_per_ref = []  # episodes each task took until its referent was recovered
    task_episode, recovered, tasks_exhausted = 0, False, False

    while not tasks_exhausted:
        a = rng.integers(env.action_space.n)
        obs_nxt, r, terminated, truncated, _ = env.step(a)
        recovered |= agent.update(obs, a, obs_nxt, r, terminated, update_skill=False)
        obs = obs_nxt

        if terminated or truncated:
            task_episode += 1
            try:
                if recovered:
                    grounding_eps_per_ref.append(task_episode)
                    task_episode, recovered = 0, False
                    env.next_task()
                obs, _ = env.reset()
            except StopIteration:
                tasks_exhausted = True

    sm = agent.ground()
    assert sm == env.export_meaning_ground_truth()
    print(f"Env {env_id}: grounded {len(sm)} words from {len(grounding_eps_per_ref)} referents in "
          f"{sum(grounding_eps_per_ref)} episodes ({np.mean(grounding_eps_per_ref):.2f} per referent). Grounding verified.")
    logger.scalar("grounding/episodes", np.sum(grounding_eps_per_ref), env_id)
    logger.scalar("grounding/stopping_time", np.mean(grounding_eps_per_ref), env_id)
    return int(np.sum(grounding_eps_per_ref))


def go_to_task(env, task):
    """Moves env on to its task-th task (canonical order: the same in every environment)."""
    while env.task < task:
        env.next_task()
        env.reset()


def training_episode(agent, env):
    """One training episode on a fresh layout of env's current task."""
    obs, _ = env.reset()
    done = False
    while not done:
        a = agent.select_action(obs=obs)
        obs_nxt, r, terminated, truncated, _ = env.step(a)
        agent.update(obs, a, obs_nxt, r, terminated)
        obs, done = obs_nxt, terminated or truncated


def learn_task(agent, train_env, eval_env, env_id, target, env_episode, args, logger):
    """Trains the agent on train_env's current task until the mean return of its last args.window evaluations (on
    eval_env, every EVAL_INTERVAL training episodes) reaches target, or args.max_task_episodes training episodes have
    been played. First, args.window evaluations before any training: if they reach target, the task takes 0 episodes.
    Evaluations are logged against env_episode + the task's training episodes so far.
    Returns (training episodes played, whether target was reached)."""
    def evaluation(episodes):
        ret, steps = evaluate(agent, eval_env, args.max_steps)
        logger.scalar(f"env_{env_id}/per_task/return", ret, env_episode + episodes)
        logger.scalar(f"env_{env_id}/per_task/steps_to_goal", steps, env_episode + episodes)
        return ret

    agent.reset_epsilon()
    if np.mean([evaluation(0) for _ in range(args.window)]) >= target:
        return 0, True

    returns, episodes = [], 0
    while episodes < args.max_task_episodes:
        training_episode(agent, train_env)
        episodes += 1
        if episodes % EVAL_INTERVAL == 0:
            returns.append(evaluation(episodes))
            if len(returns) >= args.window and np.mean(returns[-args.window:]) >= target:
                return episodes, True
    return episodes, False


def main(argv=None):
    """argv: the command-line arguments, as a list of strings (default: sys.argv's)."""
    torch.set_num_threads(TORCH_THREADS)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", default="symmetry-aware", choices=AGENTS)
    ap.add_argument("--num_envs", type=int, default=5)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--episodes-per-task", type=int, default=1000,
                    help="epsilon decays from 0.8 to 0.01 over 0.8 x this many training episodes; it restarts at every task")
    ap.add_argument("--max-task-episodes", type=int, default=10_000,
                    help="training episodes after which a task that has not reached the threshold is given up: it is "
                         "reported, and counted as this many episodes")
    ap.add_argument("--max-steps", type=int, default=20, help="episode length")
    ap.add_argument("--threshold", type=float, default=0.95,
                    help="fraction of max_return the mean greedy return must reach before the next task")
    ap.add_argument("--window", type=int, default=20, help="number of recent greedy returns averaged")
    ap.add_argument("--transfer", type=int, default=1,
                    help="1: tell the agent when the environment changes (MultiEnvAgent; symmetry-aware and multi-task "
                         "agents only). 0: one agent keeps learning across the environments")
    ap.add_argument("--seed", type=int, default=0)
    # DQN skill parameters, named as in CleanRL's dqn.py; defaults from DQNConfig
    ap.add_argument("--learning-rate", type=float, default=DQNConfig.lr)
    ap.add_argument("--batch-size", type=int, default=DQNConfig.batch_size)
    ap.add_argument("--train-frequency", type=int, default=DQNConfig.train_frequency,
                    help="environment steps per gradient step")
    ap.add_argument("--target-network-frequency", type=int, default=DQNConfig.target_network_frequency,
                    help="environment steps per target network update")
    ap.add_argument("--buffer-size", type=int, default=DQNConfig.buffer_size,
                    help="replay buffer capacity, in transitions (one buffer per skill)")
    ap.add_argument("--huber-loss", type=int, default=0, choices=(0, 1),
                    help="1: Huber TD loss in place of the squared TD error (task-conditional agents only)")
    ap.add_argument("--max-grad-norm", type=float, default=None,
                    help="clip each gradient step's global L2 norm to this, e.g. 10 (task-conditional agents only; "
                         "default: no clipping)")
    ap.add_argument("--dir", default=None,
                    help=f"name of a folder in experiments/results/{EXPERIMENT_NAME} to log the run in (default: none, "
                         f"the run goes in experiments/results/{EXPERIMENT_NAME}/runs)")
    args = ap.parse_args(argv)
    if args.transfer and args.agent not in GROUNDING_AGENTS:
        ap.error("--transfer 1 needs a symmetry-aware or multi-task agent (MultiEnvAgent wraps a MultiTaskAgent); "
                 "use --transfer 0")
    if (args.huber_loss or args.max_grad_norm is not None) and args.agent in GROUNDING_AGENTS:
        ap.error("--huber-loss and --max-grad-norm are for the task-conditional agents only")
    if args.max_grad_norm is not None and args.max_grad_norm <= 0:
        ap.error("--max-grad-norm must be positive")
    if args.num_envs < 1 or args.window < 1 or args.max_task_episodes < 1:
        ap.error("--num_envs, --window and --max-task-episodes must be at least 1")

    if args.k ** args.m > MAX_TASKS:
        raise ValueError(f"k^m = {args.k ** args.m} canonical tasks per environment, more than {MAX_TASKS}: every agent "
                         f"learns each of them to the threshold in each of the {args.num_envs} environments, and an "
                         f"agent that does not generalise learns every one of them separately, so the run would take "
                         f"very long.")

    # every parameter except dir
    run_name = (f"{args.agent}_transfer_{args.transfer}_envs_{args.num_envs}_k_{args.k}_m_{args.m}"
                f"_max_steps_{args.max_steps}_threshold_{args.threshold}_window_{args.window}"
                f"_eps_per_task_{args.episodes_per_task}_cap_{args.max_task_episodes}_seed_{args.seed}"
                f"_lr_{args.learning_rate}_batch_{args.batch_size}"
                f"_train_fr_{args.train_frequency}_target_fr_{args.target_network_frequency}_buffer_{args.buffer_size}"
                # only when on, so that runs without them keep the names they had before these options existed
                + ("_huber" if args.huber_loss else "")
                + (f"_clip_{args.max_grad_norm}" if args.max_grad_norm is not None else "")
                + "_" + datetime.now().strftime("%H_%M_%S_%f")[:-3])  # hh_mm_ss_ms
    # Every result goes to TensorBoard, and the episodes to threshold also to a JSON record; the arguments are
    # logged in TensorBoard as a text table.
    logger = ExperimentLogger(EXPERIMENT_NAME if args.dir is None else f"{EXPERIMENT_NAME}/{args.dir}", run_name, args)

    vocab_size = args.m * args.k
    def make_env(env_id):
        """The env_id-th isomorphic environment (Shapes feature_base), in the feature space shared by all of them."""
        return make_multitask_shapes(strategy="canonical", episodes_per_task=None, seed=args.seed, m=args.m, k=args.k,
                                     max_steps=args.max_steps, feature_base=env_id, num_envs=args.num_envs)

    # the observation space, ref and spec are the same in every isomorphic environment
    first_env = make_env(0)
    n_tasks, state_input_size = len(first_env.referents), spaces.flatdim(first_env.observation_space["state"])

    rate = args.episodes_per_task * args.max_steps * 0.8
    epsilon = LinearScheduler(rate=rate, start=0.8, end=0.01)

    if args.agent in GROUNDING_AGENTS:
        hidden_sizes = (state_input_size, state_input_size)
        skill_config = DQNConfig(hidden_sizes=hidden_sizes, lr=args.learning_rate, batch_size=args.batch_size,
                                train_frequency=args.train_frequency, target_network_frequency=args.target_network_frequency,
                                buffer_size=args.buffer_size)
        # feature -> the features of its property, in every environment
        property_domains = None
        if args.agent == "symmetry-aware":
            property_domains = {v: domain for env_id in range(args.num_envs)
                                for v, domain in make_env(env_id).property_domains.items()}

        agent = MultiTaskAgent(action_space=first_env.action_space, property_domains=property_domains, ref=first_env.ref, spec=first_env.ref_spec, epsilon=epsilon, seed=args.seed, skill_config=skill_config, observation_space=first_env.observation_space)

        if args.transfer:
            agent = MultiEnvAgent(agent=agent)
    else:
        # task-conditional-scratch learns its word embeddings; task-conditional-glove gets frozen GloVe ones
        word_vectors = load_word_vectors() if args.agent == "task-conditional-glove" else None
        encoder = BagOfWords(first_env.unwrapped.vocab, list(first_env.unwrapped.conditions), word_vectors)

        # both hidden layers as wide as the network's input, the joint [one-hot s ; f(u, c)]
        input_dim = state_input_size + encoder.dim
        hidden_sizes = (input_dim, input_dim)
        skill_config = DQNConfig(hidden_sizes=hidden_sizes, lr=args.learning_rate, batch_size=args.batch_size,
                                train_frequency=args.train_frequency, target_network_frequency=args.target_network_frequency,
                                buffer_size=args.buffer_size, huber_loss=bool(args.huber_loss),
                                max_grad_norm=args.max_grad_norm)

        agent = TaskConditionalAgent(action_space=first_env.action_space, observation_space=first_env.observation_space, encoder=encoder, epsilon=epsilon, seed=args.seed, skill_config=skill_config)
    first_env.close()

    # The target is dist actions away, so the best episode gets r=0 on the first dist - 1 steps and r=1 on every step after
    max_return = sum(agent.gamma ** t for t in range(3, args.max_steps))
    target = args.threshold * max_return

    for tag, value in [("setup/n_tasks", n_tasks), ("setup/vocabulary_size", vocab_size), ("setup/max_return", max_return),
                       ("setup/state_input_size", state_input_size)]:
        logger.scalar(tag, value, 0)
    record = {"args": vars(args), "n_tasks": n_tasks, "max_return": max_return, "target": target, "envs": []}

    for env_id in range(args.num_envs):
        if args.agent in GROUNDING_AGENTS:
            # EXPLICIT GROUNDING PHASE ################################################################################
            # MultiTask agents ground language explicitly, as defined in the paper, in every environment, since each
            # environment's words name other features. TaskConditional agents ground language implicitly, with no
            # separate grounding phase.
            if env_id > 0:
                if args.transfer:
                    # MultiEnvAgent: the environment has changed
                    agent.learn()
                else:
                    # not told the environment changed: it grounds the words anew, keeps its skills
                    # tabular skills start from scratch on the new features, DQN ones warm-start"
                    agent.reset_grounding()
            grounding_env = make_env(env_id)
            grounding_episodes = grounding_phase(agent, grounding_env, args.seed, env_id, logger)
            grounding_env.close()
        else:
            grounding_episodes = None

        # LEARNING PHASE ##############################################################################################
        # every task in turn, each until it reaches the threshold; evaluated on a copy of the same environment
        train_env, eval_env = make_env(env_id), make_env(env_id)
        train_env.reset(seed=args.seed)
        eval_env.reset(seed=args.seed + 1)
        episodes_to_threshold, reached = [], []
        for task in range(n_tasks):
            go_to_task(train_env, task)
            go_to_task(eval_env, task)
            words = " ".join(w for w in train_env.unwrapped.vocab if w in train_env.utterance)
            episodes, ok = learn_task(agent, train_env, eval_env, env_id, target, sum(episodes_to_threshold), args, logger)
            episodes_to_threshold.append(episodes)
            reached.append(ok)
            logger.scalar(f"env_{env_id}/episodes_to_threshold", episodes, task)
            logger.scalar(f"env_{env_id}/threshold_reached", float(ok), task)
            if ok:
                print(f"Env {env_id}, task {task} ({words}): threshold reached after {episodes} training episodes")
            else:
                print(f"WARNING: env {env_id}, task {task} ({words}) did NOT reach the threshold within "
                      f"{args.max_task_episodes} training episodes; it is given up and counted as {episodes}")
        train_env.close()
        eval_env.close()

        training, not_reached = sum(episodes_to_threshold), n_tasks - sum(reached)
        # The number the agents are compared by: every episode the environment took to reach the threshold on all its
        # tasks, the explicit grounding phase included (TaskConditional agents have none: their training only)
        total = (grounding_episodes or 0) + training
        logger.scalar("total_episodes_to_threshold", total, env_id)
        logger.scalar("training/episodes_to_threshold", training, env_id)
        logger.scalar("training/tasks_not_reached", not_reached, env_id)
        print(f"Env {env_id}: {total} episodes to the threshold on all {n_tasks} tasks ({grounding_episodes or 0} "
              f"grounding + {training} training)"
              + (f"; {not_reached} tasks did NOT reach the threshold and count as {args.max_task_episodes}"
                 if not_reached else ""))
        record["envs"].append({"env_id": env_id, "grounding_episodes": grounding_episodes,
                               "episodes_to_threshold": episodes_to_threshold, "reached": reached,
                               "training_episodes": training, "total_episodes_to_threshold": total,
                               "tasks_not_reached": not_reached})
        logger.save_json(record)  # after every environment, so a run that stops early keeps what it finished

    failed = [(e["env_id"], task) for e in record["envs"] for task, ok in enumerate(e["reached"]) if not ok]
    if failed:
        print(f"WARNING: {len(failed)} tasks did NOT reach the threshold (env, task): {failed}")
    logger.close()
    print(f"Logged to {logger.tb_dir} and {logger.json_path}")


if __name__ == "__main__":
    main()
