"""MultitaskShapes: a sequence of goal-reaching tasks over one Shapes env, with utterances.

A task is (referent, satisfaction condition). Referents (sets of features) come from a sampling
strategy, in order: the paper's sufficient / anchored sets / canonical sets (sampling_strategies.py). 
export_dataset() returns the strategy's (features, words) pairs.
Each step the agent observes the Shapes state and the utterance: the target referent's feature
names as a tuple of strings, in a random order (re-shuffled every episode), since an utterance is a set.
Vector envs: use AsyncVectorEnv(..., shared_memory=False); shared memory silently garbles strings.
Batched, obs["utterance"][j][i] is the j-th word of env i. What the agent gets of the active condition:
    cond_access="id" (default): its name, a unique id, as a string in obs["condition"] (e.g. "go-to");
        the agent cannot invoke it.
    cond_access="callable": a callable c(s, e) -> bool in info["condition"]; the agent can evaluate it
        but is not told which one it is. obs has no "condition" entry.
Ground truth (referent features, condition name, target indices) stays in attributes for
experiment code: self.referent, self.cond_name, self.unwrapped.targets, self.unwrapped.conditions.

IsomorphicShapes (make_multitask_shapes with num_envs > 1): a MultitaskShapes over one of num_envs isomorphic
Shapes envs (feature_base 0 .. num_envs - 1: the same words and tasks, disjoint features), with its features
re-indexed into a feature space shared by all of them, so that one agent can take the states of any of them.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

try:  # imported as part of the shapes package
    from .sampling_strategies import make_anchored_set, make_sufficient_set, make_canonical_set
    from .shapes import Shapes
except ImportError:  # run as a script (python shapes/viewer.py, python shapes/multitask_shapes.py)
    from sampling_strategies import make_anchored_set, make_sufficient_set, make_canonical_set
    from shapes import Shapes


STRATEGIES = {"sufficient": make_sufficient_set, "anchored": make_anchored_set, "canonical": make_canonical_set}


class MultitaskShapes(gym.Wrapper):
    def __init__(self, env, strategy="sufficient", episodes_per_task=100, cond="go-to", cond_access="id", seed=None):
        """strategy: 'sufficient' | 'anchored' | 'canonical' (all k^m referents); tasks follow its order.
        episodes_per_task: N -> next task every N episodes; None -> only when next_task() is called.
        cond: condition name held for all tasks, or 'random' (redrawn with every new referent).
        cond_access: 'id' -> condition name observed in obs['condition'] | 'callable' -> callable in info."""
        super().__init__(env)
        shapes = env.unwrapped
        self.strategy, self.episodes_per_task, self.cond_mode = strategy, episodes_per_task, cond
        self.cond_access = cond_access
        self.rng = np.random.default_rng(seed)  # random conditions; layouts use the env's np_random
        self.referents = STRATEGIES[strategy](shapes.properties)
        self.property_domains = shapes.property_domains  # feature -> features of its property (for symmetry-aware agents)
        text = lambda words: spaces.Text(max_length=max(map(len, words)), charset="".join(sorted(set("".join(words)))))
        obs = {"state": env.observation_space, "utterance": spaces.Tuple([text(shapes.vocab) for _ in range(shapes.m)])}
        if cond_access == "id":
            obs["condition"] = text(list(shapes.conditions))
        self.observation_space = spaces.Dict(obs)
        self.task, self.episode_in_task, self._advance = -1, 0, True
        shapes.outer = self  # human render mode shows this wrapper's meta()/frame()

    def next_task(self):
        """Switch to the next task at the next reset. Raises StopIteration when the strategy is used up."""
        if self.task + 1 >= len(self.referents):
            raise StopIteration(f"all {len(self.referents)} {self.strategy} referents used")
        self._advance = True

    def _new_task(self):
        shapes = self.unwrapped
        self._advance, self.task, self.episode_in_task = False, self.task + 1, 0
        # sorted features == per-property order (property feature ranges are disjoint and increasing)
        self.referent = tuple(sorted(self.referents[self.task]))
        self.cond_name = str(self.rng.choice(list(shapes.conditions))) if self.cond_mode == "random" else self.cond_mode
        self.utterance = {shapes.feat_name(v) for v in self.referent}

    def reset(self, seed=None, options=None):
        """options: next_task=True switches task (same as calling next_task() first)."""
        shapes = self.unwrapped
        if (options or {}).get("next_task"):
            self.next_task()
        if self.episodes_per_task and self.episode_in_task >= self.episodes_per_task:
            self.next_task()
        if self._advance:
            self._new_task()
        self.episode_in_task += 1
        if seed is not None:
            gym.Env.reset(shapes, seed=seed)  # seed np_random before sampling the layout
        # layout: target referent in a random spawn slot, the others uniformly random
        feats = shapes.np_random.integers(shapes.k, size=(shapes.n_refs, shapes.m))
        feats[shapes.np_random.integers(shapes.n_refs)] = [shapes.decode[v][1] for v in self.referent]
        # utterance as the agent sees it: words in a random order (sorted first: set order isn't reproducible)
        self.agent_utterance = tuple(str(w) for w in shapes.np_random.permutation(sorted(self.utterance)))
        s, _ = self.env.reset(options={"referents": feats, "goal": (self.referent, self.cond_name)})
        return self._obs(s), self._info()

    def step(self, a):
        s, r, terminated, truncated, _ = self.env.step(a)
        return self._obs(s), r, terminated, truncated, self._info()

    def export_dataset(self) -> list[tuple[set, set]]:
        """The strategy's dataset in task order: (property specification as a set of features,
        utterance as a set of words) per referent."""
        shapes = self.unwrapped
        return [(set(r), {shapes.feat_name(v) for v in r}) for r in self.referents]

    # referent access (paper assumption), exposed so agents can be given env.ref / env.ref_spec directly
    def ref(self, j):
        """Referent-indexing function of the wrapped Shapes: factor X_j -> referent index, None = bottom."""
        return self.unwrapped.ref(j)

    def ref_spec(self, e, s=None):
        """spec(e) of the wrapped Shapes: features of referent e in state s (default: current state)."""
        return self.unwrapped.ref_spec(e, s)

    def export_meaning_ground_truth(self) -> dict[str, int]:
        """Ground-truth semantic map mu: word -> feature, for every word in the vocabulary
        (same format as agent.intersective_agent's output)."""
        shapes = self.unwrapped
        return {w: shapes.meaning[w] for w in shapes.vocab}

    def _obs(self, s):
        obs = {"state": s, "utterance": self.agent_utterance}
        if self.cond_access == "id":
            obs["condition"] = self.cond_name
        return obs

    # viewer payloads: Shapes' plus the task, the utterance (as a set and as the agent sees it), the condition
    def meta(self):
        return {**self.unwrapped.meta(), "multitask": True, "strategy": self.strategy}

    def frame(self):
        shapes = self.unwrapped
        return {**shapes.frame(), "task": self.task, "episode_in_task": self.episode_in_task,
                "n_tasks": len(self.referents),
                "episodes_per_task": self.episodes_per_task, "cond": self.cond_name,
                "agent_cond": self.cond_name if self.cond_access == "id" else None,
                "utterance": [w for w in shapes.vocab if w in self.utterance],
                "agent_utterance": list(self.agent_utterance)}

    def _info(self):
        info = {"t": self.unwrapped.t, "task": self.task, "episode_in_task": self.episode_in_task,
                "utterance": set(self.utterance)}
        if self.cond_access == "callable":
            info["condition"] = self.unwrapped.conditions[self.cond_name]
        return info


class IsomorphicShapes(MultitaskShapes):
    """MultitaskShapes over one of num_envs isomorphic Shapes environments, the one with feature_base b (0 <= b <
    num_envs), with its features re-indexed into a feature space shared by all num_envs environments.

    DQN agents one-hot encode each state factor: one input unit per value the factor can take. Isomorphic environments
    have disjoint features by construction. For example, shape property of environment 1 may take factor values 28, 29, 
    and then the same property will have 48, 59 in the next environment, leaving the gap of 20 for the same property
    between the two environments. When constructing the one-hot encoding for any factor of the shape type, the agent will
    unnecessarily need to spend 20 additional units because of the gap. 
    
    IsomorphicShapes reindexes features of all isomorphic environments so each property has a continuous domain. In the
    previous example, the domain of shape property across the two environments would be 28, 29, 30, 31, leaving no gaps.
    Factor types that share the values across environments are left unchanged.

    IsomorphicShapes allows us to create a smaller DQN agent that is easier to optimise, but otherwise does not affect
    the results of the paper.
    """

    def __init__(self, env, num_envs, strategy="sufficient", episodes_per_task=100, cond="go-to", cond_access="id",
                 seed=None):
        """env: the Shapes environment; its feature_base is its index among the num_envs isomorphic environments.
        The other arguments are MultitaskShapes'."""
        super().__init__(env, strategy, episodes_per_task, cond, cond_access, seed)
        shapes = self.unwrapped
        if not 0 <= shapes.feature_base < num_envs:
            raise ValueError(f"feature_base must be in [0, num_envs) = [0, {num_envs}), got {shapes.feature_base}")
        self.num_envs = num_envs
        is_property = shapes.TYPE < shapes.m
        self._property_factors = np.flatnonzero(is_property)

        # the shared state space: property factors take num_envs * k values, the others keep theirs
        state_space = shapes.observation_space
        nvec = np.where(is_property, num_envs * shapes.k, state_space.nvec)
        start = np.where(is_property, shapes.F0 + shapes.TYPE * num_envs * shapes.k, state_space.start)
        self.observation_space = spaces.Dict({**self.observation_space.spaces,
                                              "state": spaces.MultiDiscrete(nvec, dtype=np.int64, start=start)})
        self.property_domains = {self.shared_feature(v): tuple(self.shared_feature(u) for u in domain)
                                 for v, domain in shapes.property_domains.items()}

    def shared_feature(self, v):
        """Shapes feature v -> its value in the shared feature space."""
        shapes = self.unwrapped
        b, rest = divmod(int(v) - shapes.F0, shapes.m * shapes.k)
        p, i = divmod(rest, shapes.k)
        return shapes.F0 + (p * self.num_envs + b) * shapes.k + i

    def _shared_state(self, s):
        s = s.copy()
        for j in self._property_factors:
            s[j] = self.shared_feature(s[j])
        return s

    def _obs(self, s):
        return super()._obs(self._shared_state(s))

    def ref_spec(self, e, s=None):
        """spec(e) in the shared feature space: s, if given, is a state as the agent observes it."""
        return super().ref_spec(e, self._shared_state(self.unwrapped.s) if s is None else s)

    def export_dataset(self) -> list[tuple[set, set]]:
        return [({self.shared_feature(v) for v in features}, words) for features, words in super().export_dataset()]

    def export_meaning_ground_truth(self) -> dict[str, int]:
        return {w: self.shared_feature(v) for w, v in super().export_meaning_ground_truth().items()}


def make_multitask_shapes(strategy="sufficient", episodes_per_task=100, cond="go-to", cond_access="id", seed=None,
                          num_envs=1, **shapes_kwargs):
    """A MultitaskShapes over Shapes(**shapes_kwargs). num_envs > 1: an IsomorphicShapes instead, the environment with
    shapes_kwargs' feature_base (default 0) among num_envs isomorphic ones, in their shared feature space."""
    if num_envs < 1:
        raise ValueError(f"num_envs must be at least 1, got {num_envs}")
    if num_envs > 1:
        return IsomorphicShapes(Shapes(**shapes_kwargs), num_envs, strategy, episodes_per_task, cond, cond_access, seed)
    return MultitaskShapes(Shapes(**shapes_kwargs), strategy, episodes_per_task, cond, cond_access, seed)


if "MultitaskShapes-v0" not in gym.registry:
    gym.register("MultitaskShapes-v0", entry_point=make_multitask_shapes)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Print the task sequence of a sampling strategy.")
    ap.add_argument("--strategy", default="sufficient", choices=list(STRATEGIES))
    ap.add_argument("--cond", default="go-to")
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n", type=int, default=20, help="max tasks to print")
    args = ap.parse_args()
    env = make_multitask_shapes(args.strategy, episodes_per_task=1, cond=args.cond, m=args.m, k=args.k)
    for _ in range(args.n):
        try:
            env.reset()
        except StopIteration:
            break
        print(f"task {env.task:3d}  {env.cond_name:8s} {' '.join(env.unwrapped.feat_name(v) for v in env.referent)}")
