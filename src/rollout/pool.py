"""A pool of environment workers with shared-memory observations and crash recovery."""

from __future__ import annotations

import contextlib
import math
import multiprocessing as mp
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from multiprocessing.connection import Connection, wait

import gymnasium as gym
import numpy as np

from rollout.faults import FaultConfig
from rollout.shm import SharedArray
from rollout.worker import HELLO, IDLE, SlotStart, StepRecord, WorkerConfig, worker_main


@dataclass
class Ready:
    """A worker has a fresh observation in shared memory and wants an action."""

    slot: int
    record: StepRecord


@dataclass
class Crashed:
    """The worker hosting this slot died. A replacement takes over as soon as one is warm.

    at_fault:
        this environment was running when the worker died. The other environments of the
        same worker get their own ``Crashed`` with ``at_fault`` False.
    hung:
        the worker was stopped because a step ran past the time limit.
    resumed:
        the replacement restored the last checkpoint and will continue the episode.
    lost_episode:
        the episode that was in progress is given up; the replacement starts the next
        one. False when nothing of the episode had happened yet and it can start again.
    episode_index:
        the episode that was in progress when the worker died.
    """

    slot: int
    at_fault: bool
    hung: bool
    resumed: bool
    lost_episode: bool
    episode_index: int
    life: int
    message: str


@dataclass
class _Slot:
    worker: int
    life: int = 0
    checkpoint: bytes | None = None
    checkpointable: bool | None = None
    episode_index: int = 0
    steps_in_episode: int = 0
    failures_without_progress: int = 0
    attempts: int = 0  # failures since the last new checkpoint


@dataclass
class _Worker:
    slots: tuple[int, ...]
    process: mp.process.BaseProcess | None = None
    conn: Connection | None = None
    starting: bool = False
    busy: set[int] = field(default_factory=set)
    busy_since: float = 0.0


def space_shape_dtype(space: gym.Space) -> tuple[tuple[int, ...], np.dtype]:
    if isinstance(space, gym.spaces.Discrete):
        return (), np.dtype(np.int64)
    if isinstance(space, gym.spaces.Box):
        return tuple(space.shape), np.dtype(space.dtype)
    if isinstance(space, gym.spaces.MultiDiscrete | gym.spaces.MultiBinary):
        return tuple(space.shape), np.dtype(space.dtype)
    raise TypeError(f"unsupported space {space!r}: use Box, Discrete, MultiDiscrete or MultiBinary")


def wait_precisely(conns: list[Connection], timeout: float | None) -> list:
    """``multiprocessing.connection.wait``, but accurate below a millisecond.

    The operating system calls behind it take whole milliseconds and round up, which is
    as long as a whole batch of a small network.
    """
    if timeout is None or timeout <= 0 or timeout >= 0.002:
        return wait(conns, timeout)
    end = time.perf_counter() + timeout
    while True:
        ready = wait(conns, 0)
        if ready or time.perf_counter() >= end:
            return ready
        time.sleep(5e-5)


class EnvPool:
    """``num_envs`` environments spread over subprocesses, ``envs_per_worker`` in each.

    Environments in the same worker run one after another, so sharing a worker suits
    environments whose steps are short next to the cost of a process and a message. A
    crash interrupts every environment of its worker.

    A step running longer than ``step_timeout`` seconds, reset included, counts as hung and
    its worker is replaced; ``start_timeout`` does the same while environments are built.
    An episode that fails ``max_attempts`` times without reaching a new checkpoint is
    given up, because a crash that depends only on the environment's state would repeat
    after every resume.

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
        envs_per_worker: int = 1,
        spares: int = 1,
        step_timeout: float | None = None,
        start_timeout: float | None = 120.0,
        max_attempts: int = 3,
        max_failures_without_progress: int = 10,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        if checkpoint_every < 1:
            raise ValueError("checkpoint_every must be >= 1")
        if envs_per_worker < 1:
            raise ValueError("envs_per_worker must be >= 1")
        self.make_env = make_env
        self.num_envs = num_envs
        self.fault = fault
        self.seed = seed
        self.checkpoint_every = checkpoint_every
        self.spares = spares
        self.step_timeout = step_timeout
        self.start_timeout = start_timeout
        self.max_attempts = max_attempts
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
        self._slots = [_Slot(worker=i // envs_per_worker) for i in range(num_envs)]
        self._workers = [
            _Worker(tuple(range(i, min(i + envs_per_worker, num_envs))))
            for i in range(0, num_envs, envs_per_worker)
        ]
        # One row per worker: the slot it is running (or IDLE), and since when.
        self._progress = SharedArray.create((len(self._workers), 2), np.float64)
        self._conn_to_worker: dict[Connection, int] = {}
        # No deadline can pass before this, so most calls to wait() skip the check.
        self._next_check = math.inf
        self.crashes = 0
        self.resumes = 0
        self._started = False
        self._closed = False

        # Workers without a process, and processes on their way to being usable:
        # launched (by the thread) -> warming (importing) -> warm (ready for work).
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
        self._waiting.extend(range(len(self._workers)))
        for _ in range(len(self._workers) + self.spares):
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
            alive = len(self._conn_to_worker) + len(self._warming) + len(self._warm)
            raise RuntimeError(
                f"could not start a worker process with {alive} already running: "
                f"{self._launch_error}. If this is a limit on open files or processes, raise "
                f"it (`ulimit -n`, `ulimit -u`) or put more environments in each worker."
            ) from self._launch_error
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
        """Give warm processes to workers that need one."""
        while self._waiting and self._warm:
            proc, conn = self._warm.popleft()
            try:
                conn.send(self._config(self._waiting[0]))
            except OSError:  # it died while idle
                conn.close()
                self._launch_requests.put(True)
                continue
            index = self._waiting.popleft()
            w = self._workers[index]
            w.process, w.conn = proc, conn
            self._conn_to_worker[conn] = index
            w.starting = True
            self._mark_busy(w, w.slots)

    def _config(self, index: int) -> WorkerConfig:
        starts = []
        for slot in self._workers[index].slots:
            s = self._slots[slot]
            starts.append(SlotStart(slot, s.life, s.checkpoint, s.episode_index))
        return WorkerConfig(
            worker=index,
            slots=tuple(starts),
            num_envs=self.num_envs,
            make_env=self.make_env,
            fault=self.fault,
            seed=self.seed,
            checkpoint_every=self.checkpoint_every,
            obs_spec=self._obs.spec,
            final_obs_spec=self._final.spec,
            action_spec=self._act.spec,
            progress_spec=self._progress.spec,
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
        running = [(w.process, w.conn) for w in self._workers if w.process and w.conn]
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
        self._progress.close()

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
        by_worker: dict[int, list[int]] = {}
        for slot in slots:
            by_worker.setdefault(self._slots[slot].worker, []).append(slot)
        for index, group in by_worker.items():
            conn = self._workers[index].conn
            if conn is None:
                raise RuntimeError(f"slots {group} have no worker")
            self._mark_busy(self._workers[index], group)
            # If the worker is already dead, the next wait() reports the crash.
            with contextlib.suppress(OSError, ValueError):
                conn.send(group)

    def _mark_busy(self, w: _Worker, slots: Sequence[int]) -> None:
        now = time.perf_counter()
        if not w.busy:
            w.busy_since = now
        w.busy.update(slots)
        limit = self.start_timeout if w.starting else self.step_timeout
        if limit is not None:
            self._next_check = min(self._next_check, now + limit)

    def _overdue(self) -> list[int]:
        """Workers past their deadline; also works out when to look again."""
        now = time.perf_counter()
        self._next_check = math.inf
        late = []
        for index, w in enumerate(self._workers):
            limit = self.start_timeout if w.starting else self.step_timeout
            if not w.busy or w.conn is None or limit is None:
                continue
            # Each environment of a worker gets the full limit, from when its turn began.
            deadline = max(w.busy_since, float(self._progress.array[index, 1])) + limit
            if now >= deadline and not w.conn.poll():
                late.append(index)
            else:
                self._next_check = min(self._next_check, max(deadline, now + 0.001))
        return late

    def wait(self, timeout: float | None) -> list[Ready | Crashed]:
        """Block up to ``timeout`` seconds for records, replacing dead workers.

        Returns one ``Ready`` per record received and, when a worker dies, one
        ``Crashed`` for each environment it hosted.
        The replacement's own ``Ready`` arrives in a later call. The list can be empty
        before the timeout, when a process finished starting or a deadline was checked.
        """
        events: list[Ready | Crashed] = []
        if self._next_check < math.inf:
            left = max(0.0, self._next_check - time.perf_counter())
            timeout = left if timeout is None else min(timeout, left)
        for conn in wait_precisely(
            [self._wake_recv, *self._warming, *self._conn_to_worker], timeout
        ):
            if conn is self._wake_recv:
                self._on_wake()
                continue
            if conn in self._warming:
                self._on_warm(conn)  # type: ignore[arg-type]
                continue
            index = self._conn_to_worker[conn]  # type: ignore[index]
            try:
                records: list[StepRecord] = conn.recv()  # type: ignore[union-attr]
            except (EOFError, OSError):
                events += self._recover(index, "worker process exited without a record")
                continue
            for record in records:
                if record.kind == "error":
                    events += self._recover(index, record.message, record.slot)
                else:
                    events.append(self._account(record.slot, record))
        if time.perf_counter() >= self._next_check:
            for index in self._overdue():
                events += self._recover(index, "no result within the time limit", hung=True)
        return events

    def drain(self) -> list[Ready | Crashed]:
        """Everything that has already arrived, without blocking."""
        return self.wait(0)

    def _account(self, slot: int, record: StepRecord) -> Ready:
        s = self._slots[slot]
        w = self._workers[s.worker]
        w.busy.discard(slot)
        if record.kind == "ready":
            w.starting = bool(w.busy)
            s.checkpointable = record.checkpointable
            s.episode_index = record.episode_index
            s.steps_in_episode = record.step_in_episode
        else:
            s.failures_without_progress = 0
            if record.checkpoint is not None or not s.checkpointable:
                s.attempts = 0
            if record.done:
                s.episode_index = record.episode_index + 1
                s.steps_in_episode = 0
            else:
                s.episode_index = record.episode_index
                s.steps_in_episode = record.step_in_episode + 1
        if record.checkpoint is not None:
            s.checkpoint = record.checkpoint
        return Ready(slot, record)

    def _recover(
        self, index: int, message: str, culprit: int | None = None, hung: bool = False
    ) -> list[Crashed]:
        w = self._workers[index]
        self.crashes += 1
        assert w.process is not None and w.conn is not None
        # Never join here: the other environments and the policy are waiting on this thread.
        w.process.kill()
        self._dead = [p for p in self._dead if p.is_alive()] + [w.process]
        del self._conn_to_worker[w.conn]
        w.conn.close()
        w.process, w.conn = None, None
        w.busy.clear()
        if culprit is None:
            running = int(self._progress.array[index, 0])
            # Killed from outside while idle: nobody is to blame, count it once.
            culprit = running if running in w.slots else w.slots[0]
        self._progress.array[index, 0] = IDLE
        events = [self._interrupt(slot, slot == culprit, hung, message) for slot in w.slots]
        self._waiting.append(index)
        self._assign()
        self._launch_requests.put(True)
        return events

    def _interrupt(self, slot: int, at_fault: bool, hung: bool, message: str) -> Crashed:
        """Decide how one environment of a dead worker continues."""
        s = self._slots[slot]
        if at_fault:
            s.failures_without_progress += 1
            s.attempts += 1
        if s.failures_without_progress > self.max_failures_without_progress:
            raise RuntimeError(
                f"slot {slot} died {s.failures_without_progress} times in a row without "
                f"completing a step; giving up. Last message:\n{message}"
            )
        episode_in_progress = s.episode_index
        s.life += 1
        give_up = s.attempts >= self.max_attempts
        if give_up:
            s.checkpoint = None
            s.attempts = 0
        resumed = s.checkpoint is not None
        lost = give_up or (not resumed and s.steps_in_episode > 0)
        if resumed:
            self.resumes += 1
        else:
            s.episode_index += lost
            s.steps_in_episode = 0
        return Crashed(
            slot=slot,
            at_fault=at_fault,
            hung=hung,
            resumed=resumed,
            lost_episode=lost,
            episode_index=episode_in_progress,
            life=s.life,
            message=message,
        )
