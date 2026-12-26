"""Deterministic environments and a policy double for tests."""

from __future__ import annotations

import time
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np


class LinearPolicy:
    """Argmax of a fixed random linear map: same observation, same action.

    ``seconds`` and ``per_item`` set how long a batch keeps the calling thread busy.
    """

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        seed: int = 0,
        seconds: float = 0.0,
        per_item: float = 0.0,
    ) -> None:
        self.seconds = seconds
        self.per_item = per_item
        self._w = np.random.default_rng(seed).normal(size=(obs_dim, num_actions))
        self.batch_sizes: set[int] = set()  # which sizes occurred; stays small in long runs

    def act(self, obs: np.ndarray) -> np.ndarray:
        end = time.perf_counter() + self.seconds + self.per_item * len(obs)
        self.batch_sizes.add(len(obs))
        while time.perf_counter() < end:
            pass
        return np.argmax(obs.reshape(len(obs), -1) @ self._w, axis=1)


class CounterEnv(gym.Env):
    """Deterministic counting environment with a cheap step.

    Observation: ``[step_in_episode, episode_seed % 1000, last_action]`` as float32.
    Reward: 1 if the action equals ``step_in_episode % 2``, else 0.
    Episodes last ``length`` steps. The observation carries the episode seed so two
    collections can be compared episode by episode.
    """

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(self, length: int = 20) -> None:
        self.length = length
        self.observation_space = gym.spaces.Box(-1e6, 1e6, shape=(3,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self._t = 0
        self._seed_feature = 0.0
        self._last_action = 0

    def _obs(self) -> np.ndarray:
        return np.array([self._t, self._seed_feature, self._last_action], dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._t = 0
        self._last_action = 0
        self._seed_feature = float(self.np_random.integers(0, 1000))
        return self._obs(), {}

    def step(self, action):
        action = int(action)
        reward = 1.0 if action == self._t % 2 else 0.0
        self._t += 1
        self._last_action = action
        terminated = self._t >= self.length
        return self._obs(), reward, terminated, False, {}


class UnpicklableEnv(CounterEnv):
    """A CounterEnv that refuses to pickle, to exercise restart-with-loss."""

    def __getstate__(self):
        raise TypeError("UnpicklableEnv cannot be pickled")


class TrapEnv(CounterEnv):
    """Crashes at step 5 of every third episode, whatever the action, however often it
    is resumed: a crash that depends only on the environment's state."""

    def __init__(self) -> None:
        super().__init__(length=10)
        self._trap = False

    def reset(self, *, seed=None, options=None):
        # Episode seeds of one slot are consecutive, so every third one is a trap.
        assert seed is not None
        self._trap = seed % 3 == 1
        return super().reset(seed=seed)

    def step(self, action):
        if self._trap and self._t == 5:
            raise RuntimeError("trap")
        return super().step(action)


def make_trap_env() -> gym.Env:
    return TrapEnv()


def make_counter_env(length: int = 20) -> gym.Env:
    return CounterEnv(length=length)


def make_unpicklable_env(length: int = 20) -> gym.Env:
    return UnpicklableEnv(length=length)
