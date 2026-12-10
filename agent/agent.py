import numpy as np
from agent.utils import Scheduler, ExponentialScheduler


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


class Agent:
    def __init__(self, action_space, ref, spec, lr=0.1, gamma=0.9, epsilon=None, symmetry_aware=False, seed=None):
        self.rng = np.random.default_rng(seed)
        
        self.actions = action_space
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

    def _select_skill(self, c, u) -> dict:
        skill_q_table = None
        
        if c in self.skill_library:
            skills = self.skill_library[c]
            # Note to self: Implement symmetry_aware agent later. 
            # Re-labelling should happen here probably.
            if u in skills:
                skill_q_table = skills[u]
            else:
                skill_q_table = {}
                skills[u] = skill_q_table
        else:
            skill_q_table = {}
            skills = {u: skill_q_table}
            self.skill_library[c] = skills

        return skill_q_table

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

    def _update_q_table(self, obs, a, obs_nxt, r, term):
        c = obs["condition"]
        u = frozenset(obs["utterance"])
        s = tuple(obs["state"])
        s_nxt = tuple(obs_nxt["state"])
        
        skill_q_table = self._select_skill(c=c, u=u)

        if s_nxt not in skill_q_table:
            skill_q_table[s_nxt] = np.zeros(self.actions.n)

        q_target = r + (1 - term) * self.gamma * np.max(skill_q_table[s_nxt])
        skill_q_table[s][a] += self.lr * (q_target - skill_q_table[s][a])

    def reset_epsilon(self):
        self.epsilon.reset()
    
    def select_action(self, obs):
        c = obs["condition"]
        u = frozenset(obs["utterance"])
        s = tuple(obs["state"])
        skill_q_table = self._select_skill(c=c, u=u)

        # Note to self: Considr other initialisations
        if s not in skill_q_table:
            skill_q_table[s] = np.zeros(self.actions.n)
        
        if not self.greedy_mode and self.rng.random() < self.epsilon.current:
            action = self.rng.integers(self.actions.n)
        else:
            action = self._random_argmax(a_vals=skill_q_table[s])

        if not self.greedy_mode:
            self.epsilon.step()
        return action

    def update(self, obs, a, obs_nxt, r, term):
        ready = self._update_dataset_and_check_hypothesis(obs)
        self._update_q_table(obs, a, obs_nxt, r, term)
        return ready

    def ground(self) -> dict:
        self.grounding_map = intersective_grounding(self.dataset)
        return self.grounding_map
      
        
