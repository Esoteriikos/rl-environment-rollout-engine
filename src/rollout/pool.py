"""A pool of environment workers with shared-memory observations and crash recovery."""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait

import gymnasium as gym
import numpy as np

from rollout.faults import FaultConfig
from rollout.shm import SharedArray
from rollout.worker import CMD_CLOSE, CMD_STEP, StepRecord, WorkerConfig, worker_main


@dataclass
class Ready:
    """A worker has a fresh observation in shared memory and wants an action."""

    slot: int
    record: StepRecord


@dataclass
class Crashed:
    """A worker died. A replacement has been started in the same slot.

    resumed:
        the replacement restored the last checkpoint and will continue the episode.
    lost_episode:
        the episode that was in progress cannot continue; the replacement starts the
        next episode. False when nothing of the episode had happened yet.
    episode_index:
        the episode that was in progress when the worker died.
    """

    slot: int
    resumed: bool
    lost_episode: bool
    episode_index: int
    life: int
    message: str


@dataclass
class _Slot:
    process: mp.process.BaseProcess | None = None
    conn: Connection | None = None
    life: int = 0
    checkpoint: bytes | None = None
    checkpointable: bool | None = None
    episode_index: int = 0
    steps_in_episode: int = 0
    failures_without_progress: int = 0


def space_shape_dtype(space: gym.Space) -> tuple[tuple[int, ...], np.dtype]:
    if isinstance(space, gym.spaces.Discrete):
        return (), np.dtype(np.int64)
    if isinstance(space, gym.spaces.Box):
        return tuple(space.shape), np.dtype(space.dtype)
    if isinstance(space, gym.spaces.MultiDiscrete | gym.spaces.MultiBinary):
        return tuple(space.shape), np.dtype(space.dtype)
    raise TypeError(f"unsupported space {space!r}: use Box, Discrete, MultiDiscrete or MultiBinary")


class EnvPool:
    """``num_envs`` environments, one subprocess each.

    Observations and actions live in shared memory indexed by slot; only step records
    cross the pipes. ``wait`` returns whichever slots have finished, and transparently
    restarts any worker that has died, reporting the crash as an event so the caller
    can keep its trajectory data consistent.
    """

    def __init__(
        self,
        make_env: Callable[[], gym.Env],
        num_envs: int,
        *,
        fault: FaultConfig | None = None,
        seed: int = 0,
        checkpoint_every: int = 1,
        start_method: str = "spawn",
        spares: int = 1,
        max_failures_without_progress: int = 10,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        if checkpoint_every < 1:
            raise ValueError("checkpoint_every must be >= 1")
        self.make_env = make_env
        self.num_envs = num_envs
        self.fault = fault
        self.seed = seed
        self.checkpoint_every = checkpoint_every
        self.spares = spares
        self.max_failures_without_progress = max_failures_without_progress
        self._spare_procs: list[tuple[mp.process.BaseProcess, Connection]] = []
        self._ctx = mp.get_context(start_method)

        probe = make_env()
        self.observation_space = probe.observation_space
        self.action_space = probe.action_space
        probe.close()
        obs_shape, obs_dtype = space_shape_dtype(self.observation_space)
        act_shape, act_dtype = space_shape_dtype(self.action_space)
        self._obs = SharedArray.create((num_envs, *obs_shape), obs_dtype)
        self._final = SharedArray.create((num_envs, *obs_shape), obs_dtype)
        self._act = SharedArray.create((num_envs, *act_shape), act_dtype)
        self._slots = [_Slot() for _ in range(num_envs)]
        self._conn_to_slot: dict[Connection, int] = {}
        self.crashes = 0
        self.resumes = 0
        self._started = False

    # -- lifecycle ---------------------------------------------------------------------

    def start(self) -> None:
        if self._started:
            return
        for slot in range(self.num_envs):
            self._spawn(slot)
        for _ in range(self.spares):
            self._spare_procs.append(self._launch())
        self._started = True

    def _launch(self) -> tuple[mp.process.BaseProcess, Connection]:
        """Start a worker process that waits for its configuration."""
        parent, child = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(target=worker_main, args=(child,), daemon=True, name="env-worker")
        proc.start()
        child.close()
        return proc, parent

    def _take_process(self) -> tuple[mp.process.BaseProcess, Connection]:
        """A warm spare if one is alive, else a fresh process; refill spares either way."""
        while self._spare_procs:
            proc, conn = self._spare_procs.pop(0)
            if proc.is_alive():
                if self._started:
                    self._spare_procs.append(self._launch())
                return proc, conn
            conn.close()
        return self._launch()

    def _spawn(self, slot: int) -> None:
        s = self._slots[slot]
        cfg = WorkerConfig(
            slot=slot,
            num_envs=self.num_envs,
            make_env=self.make_env,
            fault=self.fault,
            seed=self.seed,
            checkpoint_every=self.checkpoint_every,
            obs_spec=self._obs.spec,
            final_obs_spec=self._final.spec,
            action_spec=self._act.spec,
            life=s.life,
            checkpoint=s.checkpoint,
            episode_index=s.episode_index,
        )
        proc, conn = self._take_process()
        conn.send(cfg)
        s.process, s.conn = proc, conn
        self._conn_to_slot[conn] = slot

    def close(self, timeout: float = 5.0) -> None:
        for s in self._slots:
            if s.conn is not None:
                with contextlib.suppress(OSError, ValueError):
                    s.conn.send(CMD_CLOSE)
        for proc, conn in self._spare_procs:
            with contextlib.suppress(OSError, ValueError):
                conn.send(None)
            conn.close()
            proc.join(1.0)
            if proc.is_alive():
                proc.terminate()
        self._spare_procs.clear()
        deadline = time.monotonic() + timeout
        for s in self._slots:
            if s.process is not None:
                s.process.join(max(0.0, deadline - time.monotonic()))
                if s.process.is_alive():
                    s.process.terminate()
                    s.process.join(1.0)
            if s.conn is not None:
                s.conn.close()
            s.process, s.conn = None, None
        self._conn_to_slot.clear()
        self._obs.close()
        self._final.close()
        self._act.close()

    def __enter__(self) -> EnvPool:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- stepping ----------------------------------------------------------------------

    def observations(self, slots: Sequence[int]) -> np.ndarray:
        """Copy of the current observations of ``slots``, stacked along axis 0."""
        return self._obs.array[np.asarray(slots, dtype=np.intp)].copy()

    def final_observation(self, slot: int) -> np.ndarray:
        """The terminal observation of the episode that just ended in ``slot``."""
        return self._final.array[slot].copy()

    def step(self, slots: Sequence[int], actions: np.ndarray) -> None:
        """Write ``actions`` for ``slots`` into shared memory and tell those workers to step."""
        idx = np.asarray(slots, dtype=np.intp)
        self._act.array[idx] = actions
        for slot in slots:
            conn = self._slots[slot].conn
            if conn is None:
                raise RuntimeError(f"slot {slot} has no worker")
            # If the worker is already dead, the next wait() reports the crash.
            with contextlib.suppress(OSError, ValueError):
                conn.send(CMD_STEP)

    def wait(self, timeout: float | None) -> list[Ready | Crashed]:
        """Block up to ``timeout`` seconds for records, restarting dead workers.

        Returns one ``Ready`` per record received and one ``Crashed`` per worker death.
        Dead workers are replaced before this returns; the replacement's own ``Ready``
        arrives in a later call.
        """
        conns = [s.conn for s in self._slots if s.conn is not None]
        if not conns:
            return []
        events: list[Ready | Crashed] = []
        for conn in wait(conns, timeout):
            slot = self._conn_to_slot[conn]  # type: ignore[index]
            try:
                record: StepRecord = conn.recv()  # type: ignore[union-attr]
            except (EOFError, OSError, ConnectionResetError):
                events.append(self._recover(slot, "worker process exited without a record"))
                continue
            if record.kind == "error":
                events.append(self._recover(slot, record.message))
                continue
            events.append(self._account(slot, record))
        return events

    def drain(self) -> list[Ready | Crashed]:
        """Everything that has already arrived, without blocking."""
        return self.wait(0)

    def _account(self, slot: int, record: StepRecord) -> Ready:
        s = self._slots[slot]
        if record.kind == "ready":
            s.checkpointable = record.checkpointable
            s.episode_index = record.episode_index
            s.steps_in_episode = record.step_in_episode
        else:
            s.failures_without_progress = 0
            if record.done:
                s.episode_index = record.episode_index + 1
                s.steps_in_episode = 0
            else:
                s.episode_index = record.episode_index
                s.steps_in_episode = record.step_in_episode + 1
        if record.checkpoint is not None:
            s.checkpoint = record.checkpoint
        return Ready(slot, record)

    def _recover(self, slot: int, message: str) -> Crashed:
        s = self._slots[slot]
        self.crashes += 1
        if s.process is not None:
            s.process.join(2.0)
            if s.process.is_alive():
                s.process.terminate()
                s.process.join(1.0)
        if s.conn is not None:
            self._conn_to_slot.pop(s.conn, None)
            s.conn.close()
        s.process, s.conn = None, None
        s.failures_without_progress += 1
        if s.failures_without_progress > self.max_failures_without_progress:
            raise RuntimeError(
                f"slot {slot} died {s.failures_without_progress} times in a row without "
                f"completing a step; giving up. Last message:\n{message}"
            )
        episode_in_progress = s.episode_index
        s.life += 1
        if s.checkpoint is not None:
            self.resumes += 1
            resumed, lost = True, False
        else:
            resumed = False
            lost = s.steps_in_episode > 0
            if lost:
                s.episode_index += 1
            s.steps_in_episode = 0
        self._spawn(slot)
        return Crashed(
            slot=slot,
            resumed=resumed,
            lost_episode=lost,
            episode_index=episode_in_progress,
            life=s.life,
            message=message,
        )
