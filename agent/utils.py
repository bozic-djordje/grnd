from abc import ABC, abstractmethod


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
