"""Small environments used by tests and by overhead measurements."""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np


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


def make_gym_env(env_id: str, **kwargs: Any) -> gym.Env:
    """Module-level factory so ``functools.partial`` of it pickles into workers."""
    return gym.make(env_id, **kwargs)


def make_counter_env(length: int = 20) -> gym.Env:
    return CounterEnv(length=length)


def make_unpicklable_env(length: int = 20) -> gym.Env:
    return UnpicklableEnv(length=length)
