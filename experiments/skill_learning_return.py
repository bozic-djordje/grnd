import numpy as np
import argparse
from datetime import datetime
import torch
from gymnasium import spaces
from shapes.multitask_shapes import make_multitask_shapes
from agent.agent import MultiTaskAgent, TaskConditionalAgent
from agent.language import BagOfWords, load_word_vectors
from agent.skills import DQNConfig
from agent.utils import LinearScheduler
from experiments.utils import ExperimentLogger, TORCH_THREADS


EXPERIMENT_NAME = "generalisation_via_grounding"
AGENTS = ["symmetry-aware", "multi-task", "task-conditional-scratch", "task-conditional-glove"]
EVAL_EPISODES = 100         # greedy episodes per evaluation of a task
RANDOM_TASKS = 10           # random canonical tasks per random-task evaluation
RANDOM_TASK_EPISODES = 10   # greedy episodes on each of them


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


def evaluate_task(agent, env, eval_env, random_task_rng, logger, episode, start_of_task, m, k, max_steps, seed, cond):
    """Evaluate env's current task on eval_env (per_task/*); at the start of a task from the second on, also log it
    as zero_shot/* and evaluate random tasks under condition cond (random_task/*). Everything is logged at step
    `episode`, the number of training episodes so far. Returns (mean return, mean steps to goal) on the current task."""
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
        random_env = make_multitask_shapes(strategy="sufficient", episodes_per_task=RANDOM_TASK_EPISODES, cond=cond,
                                           seed=seed, m=m, k=k, max_steps=max_steps)
        random_env.referents = sample_random_tasks(random_env.unwrapped, random_task_rng, RANDOM_TASKS)
        random_env.unwrapped.np_random = np.random.default_rng(random_task_rng.integers(2**63))
        random_ret, random_steps = evaluate(agent, random_env, RANDOM_TASKS * RANDOM_TASK_EPISODES, max_steps)
        random_env.close()
        logger.scalar("random_task/return", random_ret, episode)
        logger.scalar("random_task/steps_to_goal", random_steps, episode)
    return ret, steps


def grounding_phase(agent, env, seed, logger):
    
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
    print(f"Grounded {len(sm)} words from {len(grounding_eps_per_ref)} referents in {sum(grounding_eps_per_ref)} "
          f"episodes ({np.mean(grounding_eps_per_ref):.2f} per referent). Grounding verified.")
    logger.scalar("grounding/episodes", np.sum(grounding_eps_per_ref), 0)
    logger.scalar("grounding/stopping_time", np.mean(grounding_eps_per_ref), 0)


def warmup_phase(agent, env, n_tasks, episodes_per_task, seed, logger):
    """Fills the task-conditional agent's replay buffer before it learns: for each of the first n_tasks tasks, it plays
    episodes_per_task episodes uniformly at random and stores every transition without learning from it (update with
    update_policy=False: no gradient step; epsilon is not touched). Logged as warmup/transitions."""
    rng = np.random.default_rng(seed)
    transitions = 0
    for task in range(n_tasks):
        if task > 0:
            env.next_task()  # takes effect at the next reset
        for episode in range(episodes_per_task):
            obs, _ = env.reset(seed=seed if task == episode == 0 else None)
            done = False
            while not done:
                a = rng.integers(env.action_space.n)
                obs_nxt, r, terminated, truncated, _ = env.step(a)
                agent.update(obs, a, obs_nxt, r, terminated, update_policy=False)
                obs, done, transitions = obs_nxt, terminated or truncated, transitions + 1
    print(f"Warm-up: {transitions} transitions of random play from {n_tasks} tasks stored; the replay buffer holds "
          f"{len(agent.nnet.buffer)} of them.")
    logger.scalar("warmup/transitions", transitions, 0)


def main(argv=None):
    """argv: the command-line arguments, as a list of strings (default: sys.argv's)."""
    torch.set_num_threads(TORCH_THREADS)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", default="sufficient", choices=["sufficient", "anchored", "canonical"])
    ap.add_argument("--agent", default="symmetry-aware", choices=AGENTS)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--m", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=20, help="episode length")
    ap.add_argument("--c", default="go-to",
                    help="satisfaction condition of every task: a Shapes condition (go-to, pick-up), or random: one "
                         "drawn for every new task (MultitaskShapes' cond)")
    ap.add_argument("--episodes-per-task", type=int, default=None, help="number of episodes each task is kept")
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
    ap.add_argument("--warmup-tasks", type=int, default=0,
                    help="task-conditional agents only: before learning, fill the replay buffer with the transitions of "
                         "episodes_per_task episodes of random play in each of the first N tasks (default: 0, none)")
    ap.add_argument("--skill-init", default="fresh", choices=["fresh", "transfer"],
                    help="multi-task agents only: how the skill for an utterance is initiated")
    ap.add_argument("--weights", default=None,
                    help="a multi-task agent's weights file")
    ap.add_argument("--evals-per-task", type=int, default=10,
                    help="about how many times each task is evaluated, its start and its end included")
    ap.add_argument("--dir", default=None,
                    help=f"name of a folder in experiments/results/{EXPERIMENT_NAME} to log the run in (default: none, "
                         f"the run goes in experiments/results/{EXPERIMENT_NAME}/runs)")
    args = ap.parse_args(argv)
    
    if args.evals_per_task < 2:
        ap.error("--evals-per-task must be at least 2: the start and the end of each task")
    if args.weights is not None:
        # the stored agent, and its own values for the arguments that would have made one
        agent = MultiTaskAgent.from_weights(args.weights, seed=args.seed)
        args.agent = "symmetry-aware" if agent.property_domains else "multi-task"
        for arg, field in [("learning_rate", "lr"), ("batch_size", "batch_size"), ("train_frequency", "train_frequency"),
                           ("target_network_frequency", "target_network_frequency"), ("buffer_size", "buffer_size")]:
            setattr(args, arg, getattr(agent.skill_config, field, None))
    if args.skill_init != "fresh" and args.agent.startswith("task-conditional"):
        ap.error("--skill-init is for multi-task agents: task-conditional agents have no skill library")
    if args.warmup_tasks < 0 or (args.warmup_tasks and not args.agent.startswith("task-conditional")):
        ap.error("--warmup-tasks must be 0 or more, and only task-conditional agents warm up")

    # every parameter except evals_per_task and the weights file's path (warmup_tasks, c and skill_init only when not
    # their defaults, as in runs from before they existed; weights as "loaded")
    run_name = (f"{args.agent}_{args.strategy}_k_{args.k}_m_{args.m}_max_steps_{args.max_steps}_seed_{args.seed}"
                f"_lr_{args.learning_rate}_batch_{args.batch_size}"
                f"_train_fr_{args.train_frequency}_target_fr_{args.target_network_frequency}_buffer_{args.buffer_size}"
                + (f"_warmup_{args.warmup_tasks}" if args.warmup_tasks else "")
                + (f"_c_{args.c}" if args.c != "go-to" else "")
                + (f"_init_{args.skill_init}" if args.skill_init != "fresh" else "")
                + ("_loaded" if args.weights is not None else "")
                + "_" + datetime.now().strftime("%H_%M_%S_%f")[:-3])  # hh_mm_ss_ms
    vocab_size = args.m * args.k

    if args.episodes_per_task is None:
        episodes_per_task = args.k ** args.m if args.m <= 8 else args.k ** 8
        episodes_per_task = max(1000, episodes_per_task)
    else:
        episodes_per_task = args.episodes_per_task
    train_env = make_multitask_shapes(strategy=args.strategy, episodes_per_task=None, cond=args.c, seed=args.seed, m=args.m, k=args.k, max_steps=args.max_steps)
    if args.c not in {*train_env.unwrapped.conditions, "random"}:
        ap.error(f"--c must be one of {', '.join(train_env.unwrapped.conditions)} or random, not {args.c}")
    if args.warmup_tasks > len(train_env.referents):
        ap.error(f"--warmup-tasks is at most the number of tasks, {len(train_env.referents)}")
    if args.weights is not None and agent.observation_space["state"] != train_env.observation_space["state"]:
        ap.error("--weights: the stored agent's states are not this environment's (another --m or --k)")

    # Every result goes to TensorBoard, against the number of training episodes played so far; the arguments are
    # logged there as a text table.
    logger = ExperimentLogger(EXPERIMENT_NAME if args.dir is None else f"{EXPERIMENT_NAME}/{args.dir}", run_name, args)
    # multi-task agents only: their skill library with every skill's weights, rewritten at the end of every task
    # (MultiTaskAgent.from_weights rebuilds the agent from it)
    weights_path = logger.tb_dir / "weights.pt"

    rate = episodes_per_task * args.max_steps * 0.8
    epsilon = LinearScheduler(rate=rate, start=0.8, end=0.01)

    if args.weights is not None:
        pass  # loaded above
    elif args.agent in {"symmetry-aware", "multi-task"}:
        hidden_sizes = (spaces.flatdim(train_env.observation_space["state"]), spaces.flatdim(train_env.observation_space["state"]))
        skill_config = DQNConfig(hidden_sizes=hidden_sizes, lr=args.learning_rate, batch_size=args.batch_size,
                             train_frequency=args.train_frequency, target_network_frequency=args.target_network_frequency,
                             buffer_size=args.buffer_size)
        property_domains=train_env.property_domains if args.agent == "symmetry-aware" else None
        
        agent = MultiTaskAgent(action_space=train_env.action_space, property_domains=property_domains, ref=train_env.ref, spec=train_env.ref_spec, epsilon=epsilon, seed=args.seed, skill_config=skill_config, observation_space=train_env.observation_space)
    
    else:
        # task-conditional-scratch learns its word embeddings; task-conditional-glove gets frozen GloVe ones
        word_vectors = load_word_vectors() if args.agent == "task-conditional-glove" else None
        encoder = BagOfWords(train_env.unwrapped.vocab, list(train_env.unwrapped.conditions), word_vectors)

        # both hidden layers as wide as the network's input, the joint [one-hot s ; f(u, c)]
        input_dim = spaces.flatdim(train_env.observation_space["state"]) + encoder.dim
        hidden_sizes = (input_dim, input_dim)
        skill_config = DQNConfig(hidden_sizes=hidden_sizes, lr=args.learning_rate, batch_size=args.batch_size,
                                train_frequency=args.train_frequency, target_network_frequency=args.target_network_frequency,
                                buffer_size=args.buffer_size)

        agent = TaskConditionalAgent(action_space=train_env.action_space, observation_space=train_env.observation_space, encoder=encoder, epsilon=epsilon, seed=args.seed, skill_config=skill_config)

    
    if isinstance(agent, MultiTaskAgent):
        agent.condition_transfer = args.skill_init == "transfer"

    if isinstance(agent, MultiTaskAgent) and agent.grounding_map is not None:
        # a loaded agent that has grounded language: it needs no grounding phase, but its grounding must be this env's
        if agent.grounding_map != train_env.export_meaning_ground_truth():
            ap.error("--weights: the stored agent's grounding is not this environment's")
        print(f"Loaded from {args.weights}: {sum(len(s) for s in agent.skill_library.values())} skills, "
              f"grounding verified.")
    elif isinstance(agent, MultiTaskAgent):
        # EXPLICIT GROUNDING PHASE ####################################################################################
        # MultiTask agents ground language explicitly, as defined in the paper.
        # TaskConditional agents ground language implicitly, with no separate grounding phase.
        grounding_phase(agent, train_env, args.seed, logger)
    elif args.warmup_tasks:
        # WARM-UP PHASE ###############################################################################################
        # Task-conditional agents only, with --warmup-tasks N > 0: the replay buffer starts with the transitions of
        # episodes_per_task episodes of random play in each of the first N tasks. It is played on this
        # env, as the grounding phase is; learning then starts on a fresh one.
        warmup_phase(agent, train_env, args.warmup_tasks, episodes_per_task, args.seed, logger)
    

    # LEARNING PHASE ##############################################################################################
    train_env = make_multitask_shapes(strategy=args.strategy, episodes_per_task=episodes_per_task, cond=args.c, seed=args.seed, m=args.m, k=args.k, max_steps=args.max_steps)
    n_tasks = len(train_env.referents)
    eval_interval = max(1, episodes_per_task // (args.evals_per_task - 1))

    for tag, value in [("setup/episodes_per_task", episodes_per_task), ("setup/n_tasks", n_tasks),
                       ("setup/vocabulary_size", vocab_size), ("setup/eval_interval", eval_interval)]:
        logger.scalar(tag, value, 0)

    eval_env = make_multitask_shapes(strategy=args.strategy, episodes_per_task=None, cond=args.c, seed=args.seed, m=args.m, k=args.k, max_steps=args.max_steps)
    eval_env.reset(seed=args.seed + 1)
    random_task_rng = np.random.default_rng((args.seed, 1))
    # what every evaluate_task call shares
    eval_setup = dict(agent=agent, env=train_env, eval_env=eval_env, random_task_rng=random_task_rng, logger=logger,
                      m=args.m, k=args.k, max_steps=args.max_steps, seed=args.seed, cond=args.c)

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
            if task_episode == episodes_per_task and isinstance(agent, MultiTaskAgent):
                agent.store_weights(weights_path)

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
    print(f"Logged to {logger.tb_dir}" + (", weights included" if isinstance(agent, MultiTaskAgent) else ""))



if __name__ == "__main__":
    main()
