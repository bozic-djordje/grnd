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


def make_multitask_shapes(strategy="sufficient", episodes_per_task=100, cond="go-to", cond_access="id", seed=None,
                          **shapes_kwargs):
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
