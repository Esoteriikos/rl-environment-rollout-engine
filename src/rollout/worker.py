"""The environment worker process.

One worker owns one environment. It reads actions from a shared-memory slot, writes
observations back into shared memory, and sends a small ``StepRecord`` over its pipe.
Every ``checkpoint_every`` steps it pickles its whole state (environment, last
observation, episode counters) and attaches the bytes to the record so the pool can
restart it from there if the process dies.
"""

from __future__ import annotations

import contextlib
import pickle
import signal
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from typing import Any

import gymnasium as gym
import numpy as np

from rollout.faults import FaultConfig, FaultyEnv
from rollout.shm import SharedArray, SharedSpec

CMD_STEP = "step"
HELLO = "hello"


def episode_seed(seed: int, slot: int, episode_index: int) -> int:
    """Seed for the ``episode_index``-th episode of ``slot``: fixed by (seed, slot, episode)."""
    return (seed * 1_000_003 + slot * 10_007 + episode_index) & 0x7FFF_FFFF


@dataclass(frozen=True)
class WorkerConfig:
    slot: int
    num_envs: int
    make_env: Callable[[], gym.Env]
    fault: FaultConfig | None
    seed: int
    checkpoint_every: int
    obs_spec: SharedSpec
    final_obs_spec: SharedSpec
    action_spec: SharedSpec
    life: int = 0
    checkpoint: bytes | None = None
    episode_index: int = 0


@dataclass
class StepRecord:
    """What a worker tells the pool after a reset (``ready``), a step, or a failure."""

    slot: int
    kind: str  # "ready", "step" or "error"
    episode_index: int = 0
    step_in_episode: int = 0
    reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    env_time: float = 0.0
    checkpoint: bytes | None = None
    checkpointable: bool = False
    message: str = ""

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


@dataclass
class WorkerState:
    """Everything that must survive a crash for an episode to resume exactly."""

    env: gym.Env
    last_obs: Any
    episode_index: int
    step_in_episode: int = 0
    episode_return: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


def to_env_action(space: gym.Space, value: np.ndarray) -> Any:
    if isinstance(space, gym.spaces.Discrete):
        return int(value)
    return np.asarray(value, dtype=space.dtype)


def _try_checkpoint(state: WorkerState) -> bytes | None:
    try:
        return pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        return None


def worker_main(conn: Connection) -> None:
    """Process entry point. Imports are done; say so and wait for a ``WorkerConfig``.

    Receiving the configuration as the first message, rather than as a process
    argument, lets the pool keep spare processes warm and hand a dead slot to one of
    them without paying interpreter start-up and import time again.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the pool decides when workers stop
    try:
        conn.send(HELLO)
        cfg: WorkerConfig = conn.recv()
    except (EOFError, OSError):  # the pool closed while this worker was idle
        return
    obs_shm = SharedArray.attach(cfg.obs_spec)
    final_shm = SharedArray.attach(cfg.final_obs_spec)
    act_shm = SharedArray.attach(cfg.action_spec)
    slot = cfg.slot
    try:
        if cfg.checkpoint is not None:
            state: WorkerState = pickle.loads(cfg.checkpoint)
            if isinstance(state.env, FaultyEnv):
                state.env.set_life(cfg.life)
            checkpointable = True
        else:
            env = cfg.make_env()
            if cfg.fault is not None:
                env = FaultyEnv(env, cfg.fault, slot, cfg.num_envs, cfg.seed, life=cfg.life)
            obs, _ = env.reset(seed=episode_seed(cfg.seed, slot, cfg.episode_index))
            state = WorkerState(env=env, last_obs=obs, episode_index=cfg.episode_index)
            checkpointable = _try_checkpoint(state) is not None

        obs_shm.array[slot] = state.last_obs
        conn.send(
            StepRecord(
                slot,
                "ready",
                episode_index=state.episode_index,
                step_in_episode=state.step_in_episode,
                checkpoint=_try_checkpoint(state) if checkpointable else None,
                checkpointable=checkpointable,
            )
        )
        env = state.env
        since_checkpoint = 0
        while True:
            try:
                conn.recv()
            except (EOFError, OSError):  # the pool closed, or its process is gone
                break
            action = to_env_action(env.action_space, act_shm.array[slot])
            t0 = time.perf_counter()
            obs, reward, terminated, truncated, _info = env.step(action)
            env_time = time.perf_counter() - t0
            record = StepRecord(
                slot,
                "step",
                episode_index=state.episode_index,
                step_in_episode=state.step_in_episode,
                reward=float(reward),
                terminated=bool(terminated),
                truncated=bool(truncated),
                env_time=env_time,
            )
            state.step_in_episode += 1
            state.episode_return += float(reward)
            if record.done:
                final_shm.array[slot] = obs
                state.episode_index += 1
                state.step_in_episode = 0
                state.episode_return = 0.0
                obs, _ = env.reset(seed=episode_seed(cfg.seed, slot, state.episode_index))
            state.last_obs = obs
            obs_shm.array[slot] = obs
            since_checkpoint += 1
            if checkpointable and since_checkpoint >= cfg.checkpoint_every:
                record.checkpoint = _try_checkpoint(state)
                since_checkpoint = 0
            conn.send(record)
        env.close()
    except Exception:
        with contextlib.suppress(Exception):
            conn.send(StepRecord(slot, "error", message=traceback.format_exc()))
    finally:
        obs_shm.close()
        final_shm.close()
        act_shm.close()
        conn.close()
