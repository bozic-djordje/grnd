from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces

from agent.utils import ReplayBuffer, q_network


class Skill(ABC):
    """The learner of one skill. q(s): action values in state s; update(...): learn from one transition;
    weights() / load_weights(w): what it has learned, as a picklable object, and back."""

    @abstractmethod
    def q(self, s):
        ...

    @abstractmethod
    def update(self, s, a, r, s_nxt, term):
        ...

    @abstractmethod
    def weights(self):
        ...

    @abstractmethod
    def load_weights(self, weights):
        ...


@dataclass(frozen=True)
class TabularConfig:
    """Parameters of a TabularSkill."""
    lr: float = 0.1


class TabularSkill(Skill):
    def __init__(self, n_actions, gamma, config=TabularConfig()):
        self.n_actions = n_actions
        self.gamma = gamma
        self.lr = config.lr
        self.q_table = {}

    def q(self, s):
        s = tuple(s)
        # Note to self: Considr other initialisations
        if s not in self.q_table:
            self.q_table[s] = np.zeros(self.n_actions)
        return self.q_table[s]

    def update(self, s, a, r, s_nxt, term):
        q_target = r + (1 - term) * self.gamma * np.max(self.q(s_nxt))
        q_s = self.q(s)
        q_s[a] += self.lr * (q_target - q_s[a])

    def weights(self) -> dict:
        """A copy of the Q-table: state (a tuple of ints) -> action values."""
        return {tuple(map(int, s)): q.copy() for s, q in self.q_table.items()}

    def load_weights(self, weights):
        """Replaces the Q-table with (a copy of) a weights() one."""
        self.q_table = {s: np.array(q, dtype=float) for s, q in weights.items()}


@dataclass(frozen=True)
class DQNConfig:
    """Parameters of a DQNSkill. hidden_sizes: width of each hidden layer of the Q-network (see utils.q_network).
    The defaults are CleanRL's dqn.py ones, except lr, batch_size and train_frequency (CleanRL: 2.5e-4, 128, 10),
    set for this small environment. huber_loss and max_grad_norm are off by default, as in CleanRL's dqn.py."""
    hidden_sizes: tuple = (120, 84)
    lr: float = 1e-3
    batch_size: int = 32
    train_frequency: int = 1
    target_network_frequency: int = 500
    buffer_size: int = 10_000
    tau: float = 1.0
    huber_loss: bool = False              # True: Huber TD loss (delta 1) in place of the squared TD error
    max_grad_norm: float | None = None    # clip each gradient step's global L2 norm to this; None: no clipping


class DQNSkill(Skill):
    """One skill's deep Q-network, following CleanRL's dqn.py: the network trains on minibatches from a
    replay buffer, against a target network synced every target_network_frequency steps (tau=1: copied).
    Training starts as soon as the buffer holds one batch (no warm-up phase, unlike CleanRL). Its parameters come
    from a DQNConfig. The state goes into the network one-hot encoded: each factor
    of the MultiDiscrete state_space becomes a block of nvec[j] indicators (gymnasium's spaces.flatten)."""

    def __init__(self, n_actions, gamma, rng, state_space, config=DQNConfig()):
        self.state_space = state_space
        obs_dim = spaces.flatdim(state_space)
        self.gamma = gamma
        self.batch_size = config.batch_size
        self.train_frequency = config.train_frequency
        self.target_network_frequency = config.target_network_frequency
        self.tau = config.tau
        self.loss_fn = F.huber_loss if config.huber_loss else F.mse_loss
        self.max_grad_norm = config.max_grad_norm
        self.steps = 0

        # One draw from the agent's rng seeds both the weight initialisation and the buffer's sampling
        seed = int(rng.integers(2**31))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.q_network = q_network(obs_dim, n_actions, config.hidden_sizes)
            self.target_network = q_network(obs_dim, n_actions, config.hidden_sizes)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=config.lr)
        self.buffer = ReplayBuffer(config.buffer_size, obs_dim, rng=np.random.default_rng(seed))

    def _encode(self, s):
        return spaces.flatten(self.state_space, s)

    def q(self, s):
        with torch.no_grad():
            return self.q_network(torch.as_tensor(self._encode(s), dtype=torch.float32)).numpy()

    def store(self, s, a, r, s_nxt, term):
        """Adds the transition to the replay buffer without learning from it (update does both)."""
        self.buffer.add(self._encode(s), a, r, self._encode(s_nxt), term)

    def update(self, s, a, r, s_nxt, term):
        self.store(s, a, r, s_nxt, term)
        self.steps += 1
        if len(self.buffer) < self.batch_size:
            return

        if self.steps % self.train_frequency == 0:
            s, a, r, s_nxt, term = (torch.from_numpy(x) for x in self.buffer.sample(self.batch_size))
            with torch.no_grad():
                target_max = self.target_network(s_nxt).max(dim=1).values
                td_target = r + self.gamma * target_max * (1 - term)
            q_sa = self.q_network(s).gather(1, a[:, None]).squeeze(1)
            loss = self.loss_fn(q_sa, td_target)
            self.optimizer.zero_grad()
            loss.backward()
            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), self.max_grad_norm)
            self.optimizer.step()

        if self.steps % self.target_network_frequency == 0:
            for target_param, param in zip(self.target_network.parameters(), self.q_network.parameters()):
                target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

    def weights(self) -> dict:
        """A copy of the Q-network's parameters (its state_dict). The target network, the optimiser's state and the
        replay buffer are not included."""
        return {name: w.clone() for name, w in self.q_network.state_dict().items()}

    def load_weights(self, weights):
        """Sets the Q-network and the target network to a weights() state_dict, which must come from a network of
        the same shape (DQNConfig.hidden_sizes and state_space). The optimiser's state, which belonged to the old
        weights, is cleared; the replay buffer is kept."""
        self.q_network.load_state_dict(weights)
        self.target_network.load_state_dict(weights)
        self.optimizer.state.clear()
