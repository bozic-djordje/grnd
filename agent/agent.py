import numpy as np

from agent.utils import Scheduler, ExponentialScheduler
from agent.skills import TabularSkill, DQNSkill


def intersective_grounding(dataset:list[tuple]) -> dict:
    # Initialise empty semantic map for each word
    semantic_map = {}
    for example in dataset:
        for word in example[1]:
            semantic_map[word] = None

    for word in semantic_map.keys():
        meaning: set = None
        for example in dataset:
            properties = example[0]
            words = example[1]
            if word in words:
                meaning = meaning.intersection(properties) if meaning is not None else properties
        meaning = list(meaning)
        assert(len(meaning) == 1)
        semantic_map[word] = meaning[0]
    return semantic_map


class MultiTaskAgent:
    def __init__(self, action_space, ref, spec, lr=0.1, gamma=0.9, epsilon=None, symmetry_aware=False, seed=None,
                 skill_type="tabular", observation_space=None, hidden_sizes=(120, 84)):
        
        if skill_type not in ("tabular", "dqn"):
            raise ValueError(f'skill_type must be "tabular" or "dqn", got {skill_type!r}')
        if skill_type == "dqn" and observation_space is None:
            raise ValueError('skill_type="dqn" needs observation_space to size the network')
        
        self.rng = np.random.default_rng(seed)
        self._skill_type = skill_type

        self.actions = action_space
        # Required only if skill_type is "dqn"
        self.observation_space = observation_space
        # Used only if skill_type is "dqn": width of each hidden layer of the Q-network
        self.hidden_sizes = tuple(hidden_sizes)
        self.ref = ref
        self.spec = spec
        self.lr = lr
        self.epsilon: Scheduler = epsilon if epsilon is not None else ExponentialScheduler(rate=0.999)
        self.gamma = gamma

        self.skill_library = {}
        self.hypothesis_library = {}
        self.dataset = []
        self.grounding_map = None
        self.symmetry_aware = symmetry_aware
        self.greedy_mode = False

    def _observe_referents(self, obs) -> list:
        referents = set()
        for j in range(len(obs["state"])):
            e = self.ref(j)
            if e is not None:
                referents.add(e)

        specs = []
        for e in referents:
            specs.append(self.spec(e, s=obs["state"]))
        return specs

    def _random_argmax(self, a_vals):
        q = np.asarray(a_vals)
        return self.rng.choice(np.flatnonzero(q == q.max()))

    def _make_skill(self):
        if self._skill_type == "tabular":
            return TabularSkill(n_actions=self.actions.n, gamma=self.gamma, lr=self.lr)
        return DQNSkill(n_actions=self.actions.n, gamma=self.gamma, rng=self.rng,
                        state_space=self.observation_space["state"], hidden_sizes=self.hidden_sizes)

    def _select_skill(self, c, u):
        skills = self.skill_library.setdefault(c, {})
        # Note to self: Implement symmetry_aware agent later.
        # Re-labelling should happen here probably.
        if u not in skills:
            skills[u] = self._make_skill()
        return skills[u]

    def _update_hypothesis(self, candidates, u):
        if u in self.hypothesis_library:
            self.hypothesis_library[u] = self.hypothesis_library[u].intersection(set(candidates))
        else:
            self.hypothesis_library[u] = set(candidates)

    def _update_dataset_and_check_hypothesis(self, obs) -> bool:
        candidates = self._observe_referents(obs)
        u = frozenset(obs["utterance"])
        self._update_hypothesis(candidates=candidates, u=u)

        if len(self.hypothesis_library[u]) == 1:
            target_prop_spec = set(next(iter(self.hypothesis_library[u])))
            entry = (target_prop_spec, u)
            if entry not in self.dataset:
                self.dataset.append(entry)
            next_task_ready = True
        else:
            next_task_ready = False

        return next_task_ready

    def _update_skill(self, obs, a, obs_nxt, r, term):
        skill = self._select_skill(c=obs["condition"], u=frozenset(obs["utterance"]))
        skill.update(s=obs["state"], a=a, r=r, s_nxt=obs_nxt["state"], term=term)

    def reset_epsilon(self):
        self.epsilon.reset()

    def select_action(self, obs):
        skill = self._select_skill(c=obs["condition"], u=frozenset(obs["utterance"]))

        if not self.greedy_mode and self.rng.random() < self.epsilon.current:
            action = self.rng.integers(self.actions.n)
        else:
            action = self._random_argmax(a_vals=skill.q(obs["state"]))

        if not self.greedy_mode:
            self.epsilon.step()
        return action

    def update(self, obs, a, obs_nxt, r, term):
        ready = self._update_dataset_and_check_hypothesis(obs)
        self._update_skill(obs, a, obs_nxt, r, term)
        return ready

    def ground(self) -> dict:
        self.grounding_map = intersective_grounding(self.dataset)
        return self.grounding_map
