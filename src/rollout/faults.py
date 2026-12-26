"""Delay, crash and hang injection for Gymnasium environments.

Every delay, crash and hang in this repository is injected by this module; nothing here
observes a real failure. The wrapper is used by tests and by the measurements in
``results/``.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np


class InjectedFaultError(RuntimeError):
    """Raised by a soft crash: the worker catches it and reports a crash."""


@dataclass(frozen=True)
class FaultConfig:
    """What to inject into each environment step.

    delay_mean:
        mean added delay per step in seconds, averaged over all environments.
    delay_skew:
        ratio between the slowest and the fastest environment's mean delay. 1.0 means
        every environment gets the same mean; 8.0 means the slowest environment waits
        eight times longer per step than the fastest. Means are spaced geometrically
        over the environment slots and scaled so the average stays ``delay_mean``.
    delay_jitter:
        sigma of a lognormal multiplier on each step's delay. 0 means fixed delays.
    crash_prob:
        probability, per step, that this step crashes.
    crash_kind:
        ``"hard"`` exits the worker process from inside ``step`` (nothing is reported);
        ``"soft"`` raises ``InjectedFaultError`` so the worker can report it before exiting.
    crash_at_steps:
        deterministic schedule for tests: entry ``j`` is the number of steps into the
        environment's ``j``-th life (0 = first start, 1 = after the first restart, ...)
        at which it crashes. Lives past the end of the tuple never crash on schedule.
    hang_prob, hang_at_steps:
        the same for steps that never return.
    crash_slots:
        which environment slots crash or hang. Empty means all.
    """

    delay_mean: float = 0.0
    delay_skew: float = 1.0
    delay_jitter: float = 0.0
    crash_prob: float = 0.0
    crash_kind: str = "hard"
    crash_at_steps: tuple[int, ...] = ()
    hang_prob: float = 0.0
    hang_at_steps: tuple[int, ...] = ()
    crash_slots: tuple[int, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.crash_kind not in ("hard", "soft"):
            raise ValueError(f"crash_kind must be 'hard' or 'soft', got {self.crash_kind!r}")
        if self.delay_skew < 1.0:
            raise ValueError("delay_skew must be >= 1.0")

    def delay_multipliers(self, num_envs: int) -> np.ndarray:
        """Per-slot multipliers on ``delay_mean``: geometric from 1 to ``delay_skew``,
        rescaled so their average is exactly 1."""
        if num_envs == 1:
            return np.ones(1)
        raw = np.geomspace(1.0, self.delay_skew, num_envs)
        return raw / raw.mean()

    def applies_to(self, slot: int) -> bool:
        return not self.crash_slots or slot in self.crash_slots


class FaultyEnv(gym.Wrapper):
    """Adds injected delay and crashes to ``step``.

    The random generator used for delays and probabilistic crashes is deliberately not
    part of the pickled state: a restored environment reseeds it from its new life
    number, so a crash that was drawn from the generator cannot repeat forever after
    every resume. The underlying environment's own generator is pickled as usual.
    """

    def __init__(
        self,
        env: gym.Env,
        config: FaultConfig,
        slot: int,
        num_envs: int,
        seed: int,
        life: int = 0,
    ) -> None:
        super().__init__(env)
        self.config = config
        self.slot = slot
        self.num_envs = num_envs
        self.seed = seed
        self._mean_delay = float(config.delay_mean * config.delay_multipliers(num_envs)[slot])
        self.set_life(life)

    def set_life(self, life: int) -> None:
        """Start life number ``life``: reseed the fault generator, reset the step count."""
        self.life = life
        self.steps_this_life = 0
        self._rng = np.random.default_rng([self.seed, self.slot, life, 0xFA17])

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        del state["_rng"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._rng = np.random.default_rng([self.seed, self.slot, self.life, 0xFA17])

    def _delay(self) -> float:
        if self._mean_delay <= 0:
            return 0.0
        if self.config.delay_jitter > 0:
            sigma = self.config.delay_jitter
            # Lognormal with mean 1: exp(N(-sigma^2/2, sigma)).
            mult = float(np.exp(self._rng.normal(-0.5 * sigma * sigma, sigma)))
            return self._mean_delay * mult
        return self._mean_delay

    def _due(self, at_steps: tuple[int, ...], prob: float) -> bool:
        if not self.config.applies_to(self.slot):
            return False
        if self.life < len(at_steps) and self.steps_this_life == at_steps[self.life]:
            return True
        return prob > 0 and self._rng.random() < prob

    def step(self, action):  # type: ignore[override]
        delay = self._delay()
        if delay > 0:
            time.sleep(delay)
        if self._due(self.config.hang_at_steps, self.config.hang_prob):
            while True:
                time.sleep(60)
        if self._due(self.config.crash_at_steps, self.config.crash_prob):
            if self.config.crash_kind == "hard":
                os._exit(3)
            raise InjectedFaultError(
                f"injected soft crash in slot {self.slot}, life {self.life}, "
                f"step {self.steps_this_life}"
            )
        self.steps_this_life += 1
        return self.env.step(action)
