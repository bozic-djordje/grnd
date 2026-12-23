from copy import deepcopy

import numpy as np
import torch
from gymnasium import spaces

from agent.utils import Scheduler, ExponentialScheduler
from agent.skills import TabularSkill, DQNSkill, TabularConfig, DQNConfig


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
    def __init__(self, action_space, ref, spec, gamma=0.9, epsilon=None, property_domains=None, seed=None,
                 skill_config=TabularConfig(), observation_space=None, condition_transfer=False):
        if not isinstance(skill_config, (TabularConfig, DQNConfig)):
            raise TypeError(f"skill_config must be a TabularConfig or a DQNConfig, got {type(skill_config).__name__}")
        if isinstance(skill_config, DQNConfig) and observation_space is None:
            raise ValueError("a DQNConfig needs observation_space to size the network")

        self.rng = np.random.default_rng(seed)
        self._skill_config = skill_config

        self.actions = action_space
        # Required only for DQN skills
        self.observation_space = observation_space
        self.ref = ref
        self.spec = spec
        self.epsilon: Scheduler = epsilon if epsilon is not None else ExponentialScheduler(rate=0.999)
        self.gamma = gamma
        # the parameters it was made with, which store_weights records (ref and spec as tables: _referent_tables)
        self._params = dict(action_space=action_space, gamma=gamma, epsilon=deepcopy(self.epsilon),
                            property_domains=property_domains, seed=seed, skill_config=skill_config,
                            observation_space=observation_space)

        self.skill_library = {}
        
        self.hypothesis_library = {}
        self.dataset = []
        self.grounding_map: dict = None
        self.grounding_map_inv: dict = None
        
        self.property_domains = property_domains
        self.condition_transfer = condition_transfer
        self.greedy_mode = False

    @property
    def skill_config(self):
        return self._skill_config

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
        if isinstance(self._skill_config, TabularConfig):
            return TabularSkill(n_actions=self.actions.n, gamma=self.gamma, config=self._skill_config)
        return DQNSkill(n_actions=self.actions.n, gamma=self.gamma, rng=self.rng,
                        state_space=self.observation_space["state"], config=self._skill_config)

    def _find_skill(self, c, u):
        """(skill, its utterance) the library has for utterance u under condition c, or None if it has none."""
        skills = self.skill_library.get(c, {})
        if self.property_domains and self.grounding_map and skills:
            # Symmetry-aware agent (Algorithm 2): c's one skill, its states relabelled from u to its utterance
            u_found, skill = next(iter(skills.items()))
            return skill, u_found
        return (skills[u], u) if u in skills else None

    def _select_skill(self, c, u) -> tuple:
        found = self._find_skill(c, u)
        if found is not None:
            return found

        skill, u_skill = self._make_skill(), u  # made even when it is then overwritten: the same rng draws either way
        if self.condition_transfer:
            for c_other in self.skill_library:
                source = self._find_skill(c_other, u) if c_other != c else None
                if source is not None:
                    source_skill, u_skill = source
                    skill.load_weights(source_skill.weights())
                    break
        self.skill_library.setdefault(c, {})[u_skill] = skill
        return skill, u_skill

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

    def _build_relabelling(self, u, u_found) -> dict:
        f = {}
        # For each word in the current utterance u, we need to find the corresponding feature value via grounded language and swap it
        # with the feature value of the known utterance u_found
        for w in u:
            ftr_origin = self.grounding_map[w]
            # property domains is a dictionary from features to all other features from the same domain
            dom_ftr_origin = self.property_domains[ftr_origin]
            # We need to find which w in u_found has a feature ftr_dest from the same domain as dom_fr_origin
            # One way to do this is iterate over features of dom_ftr_origin, map them back to words via an inverse of grounding map
            # and see which word exists in u_found
            for ftr_candidate in dom_ftr_origin:
                w_candidate = self.grounding_map_inv[ftr_candidate]
                if w_candidate in u_found:
                    ftr_dest = ftr_candidate
                    break
            
            f[ftr_origin] = ftr_dest
            f[ftr_dest] = ftr_origin
            
        return f
    
    def _apply_relabelling(self, f, state):
        relabelled_state = state.copy()
        for j in range(len(state)):
            e = self.ref(j)
            if e is not None:
                relabelled_state[j] = f.get(state[j], state[j])
        return relabelled_state

    def _update_skill(self, obs, a, obs_nxt, r, term):
        c = obs["condition"]
        u = frozenset(obs["utterance"])
        state = obs["state"]
        state_nxt = obs_nxt["state"]
        
        skill, u_skill = self._select_skill(c=c, u=u)
        
        if u_skill != u:
            f = self._build_relabelling(u=u, u_found=u_skill)
            state = self._apply_relabelling(f=f, state=state)
            state_nxt = self._apply_relabelling(f=f, state=state_nxt)
        
        skill.update(s=state, a=a, r=r, s_nxt=state_nxt, term=term)

    def reset_epsilon(self):
        self.epsilon.reset()

    def select_action(self, obs):
        c = obs["condition"]
        u = frozenset(obs["utterance"])
        state = obs["state"]

        skill, u_skill = self._select_skill(c=c, u=u)

        if u_skill != u:
            f = self._build_relabelling(u=u, u_found=u_skill)
            state = self._apply_relabelling(f=f, state=state)

        if not self.greedy_mode and self.rng.random() < self.epsilon.current:
            action = self.rng.integers(self.actions.n)
        else:
            action = self._random_argmax(a_vals=skill.q(state))

        if not self.greedy_mode:
            self.epsilon.step()
        return action

    def update(self, obs, a, obs_nxt, r, term, update_skill=True):
        if not self.grounding_map:
            ready = self._update_dataset_and_check_hypothesis(obs)
        else:
            ready = True
        
        if update_skill:
            self._update_skill(obs, a, obs_nxt, r, term)
        return ready

    def ground(self) -> dict:
        self.grounding_map = intersective_grounding(self.dataset)
        self.grounding_map_inv = {ftr: w for w, ftr in self.grounding_map.items()}
        return self.grounding_map

    def reset_grounding(self):
        self.hypothesis_library = {}
        self.dataset = []
        self.grounding_map: dict = None
        self.grounding_map_inv: dict = None

    def set_grounding(self, grounding_map):
        self.grounding_map = grounding_map
        self.grounding_map_inv = {ftr: w for w, ftr in self.grounding_map.items()}

    def _referent_tables(self) -> dict:
            if self.observation_space is None:
                raise ValueError("storing the agent needs its observation_space, to tabulate ref and spec")
            n = self.observation_space["state"].shape[0]
            ref = [self.ref(j) for j in range(n)]
            spec = {e: tuple(int(j) for j in self.spec(e, s=np.arange(n))) for e in set(ref) - {None}}
            return {"ref": ref, "spec": spec}

    def _load(self, data):
        stored_config = data["params"]["skill_config"]
        if type(stored_config) is not type(self._skill_config):
            raise ValueError(f"the stored skills are made from a {type(stored_config).__name__}, this agent's from a "
                                f"{type(self._skill_config).__name__}")
        self.skill_library = {}
        
        # in the stored order: symmetry-aware agents use the first
        for c, skills in data["skill_library"].items():
            self.skill_library[c] = {}
            for u, weights in skills.items():
                skill = self._make_skill()
                skill.load_weights(weights)
                self.skill_library[c][u] = skill

        grounding = data["grounding"]
        self.hypothesis_library, self.dataset = grounding["hypothesis_library"], grounding["dataset"]
        if grounding["grounding_map"] is None:
            self.grounding_map = self.grounding_map_inv = None
        else:
            self.set_grounding(grounding["grounding_map"])

    def store_weights(self, path):
        torch.save({"params": {**self._params, "condition_transfer": self.condition_transfer},
                    **self._referent_tables(),
                    "skill_library": {c: {u: skill.weights() for u, skill in skills.items()}
                                      for c, skills in self.skill_library.items()},
                    "grounding": {"hypothesis_library": self.hypothesis_library, "dataset": self.dataset,
                                  "grounding_map": self.grounding_map}}, path)

    def load_weights(self, path):
        self._load(torch.load(path, weights_only=False))

    @classmethod
    def from_weights(cls, path, **overrides):
        data = torch.load(path, weights_only=False)
        ref_table, spec_factors = data["ref"], data["spec"]
        params = {"ref": ref_table.__getitem__, "spec": lambda e, s: tuple(int(s[j]) for j in spec_factors[e]),
                  **data["params"], **overrides}
        agent = cls(**params)
        agent._load(data)
        return agent


class MultiEnvAgent:

    def __init__(self, agent: MultiTaskAgent):
        self._env_id = 0
        self.agent = agent
        self.grounding_maps: dict[dict] = {}

        self.ref = self.agent.ref
        self.gamma = self.agent.gamma

        self.__grounding_phase = True

    def reset_epsilon(self):
        self.agent.epsilon.reset()

    @property
    def greedy_mode(self):
        return self.agent.greedy_mode

    @greedy_mode.setter
    def greedy_mode(self, value):
        self.agent.greedy_mode = value

    def learn(self):
        self.agent.reset_grounding()
        self.__grounding_phase = True
        self._env_id += 1

    def _relabel(self, state):
        # The assumption is that the agent always grounds language first, before it starts learning.
        # It then learns on the current environment until it reaches certain performance, after which it
        # is presented with an isomorphic environment
        if len(self.grounding_maps.keys()) < 2:
            return state

        # If we have grounded language at least twice, the agent must have fully learned to perform in the first
        # isomorphic environment (with id 0). The two lines below build f.
        gm_transfer = self.grounding_maps[0]
        gm_current = self.grounding_maps[self._env_id]
        f = {ftr: gm_transfer[w] for w, ftr in gm_current.items()}

        relabelled_state = state.copy()
        for j in range(len(state)):
            e = self.ref(j)
            if e is not None:
                relabelled_state[j] = f.get(state[j], state[j])

        return relabelled_state
    
    def select_action(self, obs):
        if self.__grounding_phase:
            return self.agent.rng.integers(self.agent.actions.n)
        
        obs = {**obs, "state": self._relabel(obs["state"])}
        return self.agent.select_action(obs=obs)

    def update(self, obs, a, obs_nxt, r, term, update_skill=True):
        if self.__grounding_phase:
            if update_skill:
                raise RuntimeError("still grounding: call ground() before learning skills")
        else:
            obs = {**obs, "state": self._relabel(obs["state"])}
            obs_nxt = {**obs_nxt, "state": self._relabel(obs_nxt["state"])}
            
        ready = self.agent.update(obs=obs, a=a, obs_nxt=obs_nxt, r=r, term=term, update_skill=update_skill)
        return ready

    def ground(self) -> dict:
        if self._env_id in self.grounding_maps:
            return self.grounding_maps[self._env_id]

        if not self.__grounding_phase:
            return {}
        
        gm = self.agent.ground()
        self.grounding_maps[self._env_id] = gm
        self.agent.set_grounding(grounding_map=self.grounding_maps[0])
        self.__grounding_phase = False
        return gm


class TaskConditionalAgent:
    def __init__(self, action_space, observation_space, encoder, gamma=0.9, epsilon=None, seed=None,
                 skill_config=DQNConfig()):
        """A policy pi(a | s, u, c) for every task: one DQNSkill over the state and the encoding f(u, c) of the
        utterance u and condition c. encoder: f, a BagOfWords (agent/language.py) or any callable
        (utterance, condition) -> vector with the vector's length in .dim. The network receives the one-hot state
        followed by f(u, c) (spaces.flatten of a Dict space). It does not ground language."""
        self.rng = np.random.default_rng(seed)
        self.actions = action_space
        self.encoder = encoder
        self.epsilon: Scheduler = epsilon if epsilon is not None else ExponentialScheduler(rate=0.999)
        self.gamma = gamma
        self.greedy_mode = False

        input_space = spaces.Dict({"state": observation_space["state"],
                                   "task": spaces.Box(-np.inf, np.inf, (encoder.dim,), np.float32)})
        self.nnet = DQNSkill(n_actions=action_space.n, gamma=gamma, rng=self.rng, state_space=input_space,
                              config=skill_config)

    def _input(self, obs):
        return {"state": obs["state"], "task": self.encoder(obs["utterance"], obs["condition"])}

    def _random_argmax(self, a_vals):
        q = np.asarray(a_vals)
        return self.rng.choice(np.flatnonzero(q == q.max()))

    def reset_epsilon(self):
        self.epsilon.reset()

    def select_action(self, obs):
        if not self.greedy_mode and self.rng.random() < self.epsilon.current:
            action = self.rng.integers(self.actions.n)
        else:
            action = self._random_argmax(a_vals=self.nnet.q(self._input(obs)))

        if not self.greedy_mode:
            self.epsilon.step()
        return action

    def update(self, obs, a, obs_nxt, r, term, update_policy=True):
        """update_policy=False: only store the transition in the replay buffer (warm-up), with no gradient step."""
        s, s_nxt = self._input(obs), self._input(obs_nxt)
        if update_policy:
            self.nnet.update(s=s, a=a, r=r, s_nxt=s_nxt, term=term)
        else:
            self.nnet.store(s=s, a=a, r=r, s_nxt=s_nxt, term=term)
