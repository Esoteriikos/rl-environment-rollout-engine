"""The environment worker process.

One worker hosts one or more environments and steps them one after another. It reads
actions from shared memory, writes observations back, and sends small ``StepRecord``s
over its pipe. Every ``checkpoint_every`` steps of an environment it pickles that
environment's whole state (environment, last observation, episode counters) and attaches
the bytes to the record, so the pool can continue from there if the process dies.
"""

from __future__ import annotations

import contextlib
import pickle
import signal
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import Any

import gymnasium as gym
import numpy as np

from rollout.faults import FaultConfig, FaultyEnv
from rollout.shm import SharedArray, SharedSpec

HELLO = "hello"

# Records of a multi-environment step are sent together, but none waits longer than this.
FLUSH_SECONDS = 0.001
IDLE = -1.0


def episode_seed(seed: int, slot: int, episode_index: int) -> int:
    """Seed for the ``episode_index``-th episode of ``slot``: fixed by (seed, slot, episode)."""
    return (seed * 1_000_003 + slot * 10_007 + episode_index) & 0x7FFF_FFFF


@dataclass(frozen=True)
class SlotStart:
    """Where one environment starts: from a checkpoint, or at the reset of an episode."""

    slot: int
    life: int = 0
    checkpoint: bytes | None = None
    episode_index: int = 0


@dataclass(frozen=True)
class WorkerConfig:
    worker: int
    slots: tuple[SlotStart, ...]
    num_envs: int
    make_env: Callable[[], gym.Env]
    fault: FaultConfig | None
    seed: int
    checkpoint_every: int
    obs_spec: SharedSpec
    final_obs_spec: SharedSpec
    action_spec: SharedSpec
    progress_spec: SharedSpec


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
    finished: float = 0.0  # perf_counter, which processes on one machine can compare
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


def to_env_action(space: gym.Space, value: np.ndarray) -> Any:
    if isinstance(space, gym.spaces.Discrete):
        return int(value)
    return np.asarray(value, dtype=space.dtype)


def _try_checkpoint(state: WorkerState) -> bytes | None:
    try:
        return pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        return None


@dataclass
class Arrays:
    """The worker's views into the pool's shared memory."""

    obs: np.ndarray
    final_obs: np.ndarray
    action: np.ndarray
    progress: np.ndarray

    def begin(self, slot: int) -> None:
        """Publish which environment is running and since when, so the pool can tell
        which one brought the process down."""
        # perf_counter reads one system-wide clock here, so processes can compare it.
        self.progress[1] = time.perf_counter()
        self.progress[0] = slot

    def end(self) -> None:
        self.progress[0] = IDLE


class HostedEnv:
    """One environment, its episode counters and its checkpoints."""

    def __init__(self, cfg: WorkerConfig, start: SlotStart, arrays: Arrays) -> None:
        self.cfg = cfg
        self.slot = slot = start.slot
        self.arrays = arrays
        self.since_checkpoint = 0
        if start.checkpoint is not None:
            self.state: WorkerState = pickle.loads(start.checkpoint)
            if isinstance(self.state.env, FaultyEnv):
                self.state.env.set_life(start.life)
            checkpoint: bytes | None = start.checkpoint
        else:
            env = cfg.make_env()
            if cfg.fault is not None:
                env = FaultyEnv(env, cfg.fault, slot, cfg.num_envs, cfg.seed, life=start.life)
            obs, _ = env.reset(seed=episode_seed(cfg.seed, slot, start.episode_index))
            self.state = WorkerState(env=env, last_obs=obs, episode_index=start.episode_index)
            checkpoint = _try_checkpoint(self.state)
        self.checkpointable = checkpoint is not None
        arrays.obs[slot] = self.state.last_obs
        self.ready = StepRecord(
            slot,
            "ready",
            episode_index=self.state.episode_index,
            step_in_episode=self.state.step_in_episode,
            checkpoint=checkpoint,
            checkpointable=self.checkpointable,
            finished=time.perf_counter(),
        )

    def step(self) -> StepRecord:
        state, slot = self.state, self.slot
        action = to_env_action(state.env.action_space, self.arrays.action[slot])
        t0 = time.perf_counter()
        obs, reward, terminated, truncated, _info = state.env.step(action)
        record = StepRecord(
            slot,
            "step",
            episode_index=state.episode_index,
            step_in_episode=state.step_in_episode,
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
        )
        state.step_in_episode += 1
        if record.done:
            self.arrays.final_obs[slot] = obs
            state.episode_index += 1
            state.step_in_episode = 0
            seed = episode_seed(self.cfg.seed, slot, state.episode_index)
            obs, _ = state.env.reset(seed=seed)
        record.env_time = time.perf_counter() - t0
        state.last_obs = obs
        self.arrays.obs[slot] = obs
        record.finished = time.perf_counter()
        self.since_checkpoint += 1
        if self.checkpointable and self.since_checkpoint >= self.cfg.checkpoint_every:
            record.checkpoint = _try_checkpoint(state)
            self.since_checkpoint = 0
        return record


def worker_main(conn: Connection) -> None:
    """Process entry point. Imports are done; say so and wait for a ``WorkerConfig``.

    Receiving the configuration as the first message, rather than as a process
    argument, lets the pool keep spare processes warm and hand the environments of a
    dead worker to one of them without paying start-up and import time again.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the pool decides when workers stop
    try:
        conn.send(HELLO)
        cfg: WorkerConfig = conn.recv()
    except (EOFError, OSError):  # the pool closed while this worker was idle
        return
    specs = (cfg.obs_spec, cfg.final_obs_spec, cfg.action_spec, cfg.progress_spec)
    shared = [SharedArray.attach(spec) for spec in specs]
    obs, final_obs, action, progress = (s.array for s in shared)
    arrays = Arrays(obs, final_obs, action, progress[cfg.worker])
    del obs, final_obs, action, progress
    slot = cfg.slots[0].slot
    records: list[StepRecord] = []
    try:
        hosted: dict[int, HostedEnv] = {}
        for start in cfg.slots:
            slot = start.slot
            arrays.begin(slot)
            hosted[slot] = HostedEnv(cfg, start, arrays)
            arrays.end()
            conn.send([hosted[slot].ready])
        while True:
            try:
                slots: list[int] = conn.recv()
            except (EOFError, OSError):  # the pool closed, or its process is gone
                break
            flushed = time.perf_counter()
            for slot in slots:
                arrays.begin(slot)
                records.append(hosted[slot].step())
                arrays.end()
                if time.perf_counter() - flushed >= FLUSH_SECONDS:
                    conn.send(records)
                    records = []
                    flushed = time.perf_counter()
            if records:
                conn.send(records)
                records = []
        for env in hosted.values():
            env.state.env.close()
    except Exception:
        with contextlib.suppress(Exception):
            conn.send([*records, StepRecord(slot, "error", message=traceback.format_exc())])
    finally:
        arrays.obs = arrays.final_obs = arrays.action = arrays.progress = np.empty(0)
        for s in shared:
            s.close()
        conn.close()
