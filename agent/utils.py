from abc import ABC, abstractmethod

import numpy as np
import torch.nn as nn


class Scheduler(ABC):
    def __init__(self, rate, start: float=0.9, end: float=0.1):
        self.rate = rate
        self.start = start
        self.end = end
        self.current = start

    @abstractmethod
    def decay_func(self):
        pass

    def step(self):
        self.current = max(self.end, self.decay_func())
        return self.current

    def reset(self):
        self.current = self.start


class LinearScheduler(Scheduler):
    """Goes linearly from start to end in `rate` steps."""
    def decay_func(self):
        return self.current - (self.start - self.end) / self.rate


class ExponentialScheduler(Scheduler):
    """Multiplies by `rate` every step until it reaches end."""
    def decay_func(self):
        return self.current * self.rate


class ReplayBuffer:
    """Fixed-size buffer of transitions (s, a, r, s_nxt, term) in preallocated numpy arrays; once full, each
    new transition overwrites the oldest. States are stored as float32."""

    def __init__(self, capacity, obs_dim, rng=None):
        self.capacity = capacity
        self.rng = rng if rng is not None else np.random.default_rng()
        self.s = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.s_nxt = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.term = np.zeros(capacity, dtype=np.float32)
        self.pos = 0   # where the next transition goes
        self.size = 0  # transitions stored, at most capacity

    def __len__(self):
        return self.size

    def add(self, s, a, r, s_nxt, term):
        self.s[self.pos] = s
        self.a[self.pos] = a
        self.r[self.pos] = r
        self.s_nxt[self.pos] = s_nxt
        self.term[self.pos] = term
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        """batch_size transitions drawn uniformly with replacement, as arrays (s, a, r, s_nxt, term)."""
        idx = self.rng.integers(self.size, size=batch_size)
        return self.s[idx], self.a[idx], self.r[idx], self.s_nxt[idx], self.term[idx]


def q_network(obs_dim, n_actions, hidden_sizes=(120, 84)):
    """MLP from obs_dim inputs to one Q-value per action: a Linear + ReLU for each entry of hidden_sizes (its
    width), then a Linear output layer. (120, 84) is CleanRL's dqn.py; () gives a linear Q-function."""
    layers, in_dim = [], obs_dim
    for width in hidden_sizes:
        layers += [nn.Linear(in_dim, width), nn.ReLU()]
        in_dim = width
    layers.append(nn.Linear(in_dim, n_actions))
    return nn.Sequential(*layers)
