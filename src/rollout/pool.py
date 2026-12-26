"""A pool of environment workers with shared-memory observations and crash recovery."""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait

import gymnasium as gym
import numpy as np

from rollout.faults import FaultConfig
from rollout.shm import SharedArray
from rollout.worker import CMD_STEP, HELLO, StepRecord, WorkerConfig, worker_main


@dataclass
class Ready:
    """A worker has a fresh observation in shared memory and wants an action."""

    slot: int
    record: StepRecord


@dataclass
class Crashed:
    """A worker died. A replacement will take the same slot as soon as one is warm.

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
        self._ctx = mp.get_context("spawn")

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
        self._closed = False

        # Slots without a worker, and workers on their way to being usable:
        # launched (by the thread) -> warming (importing) -> warm (ready for a slot).
        self._waiting: deque[int] = deque()
        self._launched: deque[tuple[mp.process.BaseProcess, Connection]] = deque()
        self._warming: dict[Connection, mp.process.BaseProcess] = {}
        self._warm: deque[tuple[mp.process.BaseProcess, Connection]] = deque()
        self._dead: list[mp.process.BaseProcess] = []
        self._failed_launches = 0
        self._launch_error: Exception | None = None
        self._launch_requests: queue.SimpleQueue[bool] = queue.SimpleQueue()
        self._wake_recv, self._wake_send = self._ctx.Pipe(duplex=False)
        self._launcher = threading.Thread(
            target=self._launch_loop, name="env-launcher", daemon=True
        )

    # -- lifecycle ---------------------------------------------------------------------

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._waiting.extend(range(self.num_envs))
        for _ in range(self.num_envs + self.spares):
            self._launch_requests.put(True)
        self._launcher.start()

    def _launch(self) -> tuple[mp.process.BaseProcess, Connection]:
        """Start a worker process. It says ``HELLO`` once its imports are done."""
        parent, child = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(target=worker_main, args=(child,), daemon=True, name="env-worker")
        proc.start()
        child.close()
        return proc, parent

    def _launch_loop(self) -> None:
        """Launcher thread: creating a process takes long enough to stall the collector."""
        while self._launch_requests.get():
            try:
                self._launched.append(self._launch())
            except Exception as exc:
                self._launch_error = exc
            self._wake_send.send_bytes(b"1")

    def _on_wake(self) -> None:
        self._wake_recv.recv_bytes()
        if self._launch_error is not None:
            raise RuntimeError("could not start a worker process") from self._launch_error
        while self._launched:
            proc, conn = self._launched.popleft()
            self._warming[conn] = proc

    def _on_warm(self, conn: Connection) -> None:
        proc = self._warming.pop(conn)
        try:
            assert conn.recv() == HELLO
        except (EOFError, OSError) as exc:
            conn.close()
            self._failed_launches += 1
            if self._failed_launches > self.max_failures_without_progress:
                raise RuntimeError(
                    "worker processes keep exiting during start-up; if this is a script, "
                    "guard its entry point with `if __name__ == '__main__':`"
                ) from exc
            self._launch_requests.put(True)
            return
        self._failed_launches = 0
        self._warm.append((proc, conn))
        self._assign()

    def _assign(self) -> None:
        """Give warm workers to slots that need one."""
        while self._waiting and self._warm:
            proc, conn = self._warm.popleft()
            try:
                conn.send(self._config(self._waiting[0]))
            except OSError:  # it died while idle
                conn.close()
                self._launch_requests.put(True)
                continue
            slot = self._waiting.popleft()
            s = self._slots[slot]
            s.process, s.conn = proc, conn
            self._conn_to_slot[conn] = slot

    def _config(self, slot: int) -> WorkerConfig:
        s = self._slots[slot]
        return WorkerConfig(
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

    def close(self, timeout: float = 5.0) -> None:
        if self._closed:
            return
        self._closed = True
        if self._launcher.is_alive():
            self._launch_requests.put(False)
            while self._launcher.is_alive():
                self._launcher.join(0.1)
        idle = [*self._launched, *self._warm, *((p, c) for c, p in self._warming.items())]
        for proc, conn in idle:
            proc.terminate()
            conn.close()
        running = [(s.process, s.conn) for s in self._slots if s.process and s.conn]
        for _, conn in running:
            conn.close()  # a worker leaves its loop when its pipe closes
        deadline = time.monotonic() + timeout
        for proc, _ in running:
            proc.join(max(0.0, deadline - time.monotonic()))
            if proc.is_alive():
                proc.terminate()
        for proc in [*(p for p, _ in idle), *(p for p, _ in running), *self._dead]:
            proc.join(1.0)
        self._wake_send.close()
        self._wake_recv.close()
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
        """Block up to ``timeout`` seconds for records, replacing dead workers.

        Returns one ``Ready`` per record received and one ``Crashed`` per worker death.
        The replacement's own ``Ready`` arrives in a later call. The list can be empty
        before the timeout, when a worker finished starting but none finished a step.
        """
        events: list[Ready | Crashed] = []
        for conn in wait([self._wake_recv, *self._warming, *self._conn_to_slot], timeout):
            if conn is self._wake_recv:
                self._on_wake()
                continue
            if conn in self._warming:
                self._on_warm(conn)  # type: ignore[arg-type]
                continue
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
        assert s.process is not None and s.conn is not None
        # Never join here: the other environments and the policy are waiting on this thread.
        s.process.terminate()
        self._dead = [p for p in self._dead if p.is_alive()] + [s.process]
        del self._conn_to_slot[s.conn]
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
        self._waiting.append(slot)
        self._assign()
        self._launch_requests.put(True)
        return Crashed(
            slot=slot,
            resumed=resumed,
            lost_episode=lost,
            episode_index=episode_in_progress,
            life=s.life,
            message=message,
        )
