import numpy as np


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
    def __init__(self, action_space, ref, spec, seed=None):
        self.rng = np.random.default_rng(seed)
        self.q_table = {}
        self.actions = action_space
        self.ref = ref
        self.spec = spec

        self.hypothesis = None
        self.recovered_dataset = []
        self.sm = None

    def observe_referents(self, s) -> list:
        referents = set()
        for j in range(len(s["state"])):
            e = self.ref(j) 
            if e is not None:
                referents.add(e)
        
        specs = []
        for e in referents:
            specs.append(self.spec(e, s=s["state"]))
        return specs

    def ground(self) -> dict:
        self.sm = intersective_grounding(self.recovered_dataset)
        return self.sm

    def select_action(self, s):
        if not self.q_table:
            return self.rng.integers(self.actions.n)

    def _update_hypothesis(self, candidates):
        if self.hypothesis is None:
            self.hypothesis = set(candidates)
        else:
            self.hypothesis = self.hypothesis.intersection(set(candidates))

    def update_dataset(self, s) -> bool:
        candidates = self.observe_referents(s)
        self._update_hypothesis(candidates=candidates)

        if len(self.hypothesis) == 1:
            target_prop_spec = set(next(iter(self.hypothesis)))
            self.recovered_dataset.append((target_prop_spec, set(s["utterance"])))
            self.hypothesis = None
            return True
        else:
            return False

    def update(self, s, a, r, done):
        self.update_dataset(s)

      
        
