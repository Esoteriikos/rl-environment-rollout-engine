"""Environment factories that pickle into spawned workers."""

from __future__ import annotations

from typing import Any

import gymnasium as gym


def make_gym_env(env_id: str, **kwargs: Any) -> gym.Env:
    """Module-level factory so ``functools.partial`` of it pickles into workers."""
    return gym.make(env_id, **kwargs)
