"""The collector: forms policy batches from whichever environments are ready.

A ``BatchRule`` says how many environments to wait for and how long the oldest ready one
may be held. Transitions of an environment that can be checkpointed are held back until a
checkpoint covers them, so a crash drops only steps that will be re-done and the replay
on disk never holds a transition twice.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from rollout.metrics import Metrics
from rollout.pool import Crashed, EnvPool, Ready
from rollout.replay import ReplayWriter, Transition
from rollout.rule import AdaptiveRule, BatchRule
from rollout.worker import StepRecord

if TYPE_CHECKING:
    from rollout.policy import Policy


@dataclass
class _Episode:
    episode_id: int
    episode_index: int
    first_row: int
    length: int = 0
    episode_return: float = 0.0


class Collector:
    def __init__(
        self,
        pool: EnvPool,
        policy: Policy,
        writer: ReplayWriter | None = None,
        *,
        total_steps: int,
        rule: BatchRule | None = None,
        max_seconds: float | None = None,
    ) -> None:
        self.pool = pool
        self.policy = policy
        self.writer = writer
        self.total_steps = total_steps
        self.rule = rule if rule is not None else AdaptiveRule()
        self.max_seconds = max_seconds
        n = pool.num_envs
        self.metrics = Metrics(num_envs=n)
        self._ready: dict[int, float] = {}
        self._pending: dict[int, float] = {}
        self._last_obs: list[np.ndarray | None] = [None] * n
        self._last_action: list[np.ndarray | None] = [None] * n
        self._staged: list[list[Transition]] = [[] for _ in range(n)]
        self._checkpointable: list[bool] = [False] * n
        self._episode: list[_Episode | None] = [None] * n
        self._crashed_at: dict[int, float] = {}
        self._next_episode_id = 0
        self._committed = 0

    # -- main loop ---------------------------------------------------------------------

    def run(self) -> Metrics:
        m = self.metrics
        pool = self.pool
        t0 = time.perf_counter()
        pool.start()
        while len(self._ready) < pool.num_envs:
            self._handle(pool.wait(None), time.perf_counter())
        # The first call to a policy pays for device set-up; keep it out of the measurements.
        self.policy.act(pool.observations(range(pool.num_envs)))
        start = time.perf_counter()
        m.startup_time = start - t0
        policy_free_at = start
        deadline = None if self.max_seconds is None else start + self.max_seconds
        try:
            while self._committed < self.total_steps:
                now = time.perf_counter()
                if deadline is not None and now >= deadline:
                    break
                slots = self._gather(deadline)
                if not slots:
                    continue
                batch_start = time.perf_counter()
                wait = batch_start - policy_free_at
                m.learner_wait_time += wait
                m.waits.append(wait)
                obs = pool.observations(slots)
                actions = self.policy.act(obs)
                policy_free_at = time.perf_counter()
                m.policy_busy_time += policy_free_at - batch_start
                m.batches += 1
                m.batch_sizes.append(len(slots))
                sent_at = time.perf_counter()
                for i, slot in enumerate(slots):
                    self._last_obs[slot] = obs[i]
                    self._last_action[slot] = np.asarray(actions[i])
                    del self._ready[slot]
                    self._pending[slot] = sent_at
                pool.step(slots, actions)
                self.rule.observe_batch(len(slots), time.perf_counter() - batch_start)
        finally:
            m.wall_time = time.perf_counter() - start
            m.rule = str(self.rule)
            self._finish()
        return m

    def _gather(self, deadline: float | None) -> list[int]:
        """Block until the batch rule says fire; return the slots to step."""
        pool = self.pool
        opened = time.perf_counter()
        while True:
            now = time.perf_counter()
            if self._ready:
                if not self._pending:
                    break  # nothing else can arrive; fire with what we have
                size, max_wait = self.rule.plan(self._ready, self._pending, now, now - opened)
                oldest = min(self._ready.values())
                if len(self._ready) >= size:
                    break
                if max_wait is not None and now - oldest >= max_wait:
                    break
                timeout = None if max_wait is None else oldest + max_wait - now
            else:
                # With nothing pending every slot is between crash and ready: poll for
                # the replacements. Otherwise block until a step record arrives.
                timeout = 1.0 if not self._pending else None
            if deadline is not None:
                remaining = deadline - now
                if remaining <= 0:
                    return []
                timeout = remaining if timeout is None else min(timeout, remaining)
            events = pool.wait(timeout)
            self._handle(events, time.perf_counter())
        # Sweep in anything that has arrived meanwhile without blocking.
        self._handle(pool.drain(), time.perf_counter())
        return sorted(self._ready)

    # -- events ------------------------------------------------------------------------

    def _handle(self, events: list[Ready | Crashed], now: float) -> None:
        for ev in events:
            if isinstance(ev, Crashed):
                self._on_crash(ev, now)
            elif ev.record.kind == "ready":
                self._on_ready(ev.slot, ev.record, now)
            else:
                self._on_step(ev.slot, ev.record)

    def _on_ready(self, slot: int, rec: StepRecord, now: float) -> None:
        self._checkpointable[slot] = rec.checkpointable
        if slot in self._crashed_at:
            self.metrics.restart_latencies.append(now - self._crashed_at.pop(slot))
        self._ready[slot] = rec.finished

    def _on_step(self, slot: int, rec: StepRecord) -> None:
        pool = self.pool
        m = self.metrics
        m.env_step_times.append(rec.env_time)
        next_obs = pool.final_observation(slot) if rec.done else pool.observations([slot])[0]
        last_obs = self._last_obs[slot]
        last_action = self._last_action[slot]
        assert last_obs is not None and last_action is not None
        t = Transition(
            obs=last_obs,
            next_obs=next_obs,
            action=last_action,
            reward=rec.reward,
            terminated=rec.terminated,
            truncated=rec.truncated,
            env_id=slot,
            episode_index=rec.episode_index,
            step=rec.step_in_episode,
        )
        if self._checkpointable[slot]:
            self._staged[slot].append(t)
            if rec.checkpoint is not None:
                self._commit(slot)
        else:
            self._commit_one(slot, t)
        self.rule.observe_step(slot, rec.finished - self._pending.pop(slot))
        self._ready[slot] = rec.finished

    def _on_crash(self, ev: Crashed, now: float) -> None:
        m = self.metrics
        m.crashes += ev.at_fault
        m.hangs += ev.at_fault and ev.hung
        self._crashed_at[ev.slot] = now
        self._pending.pop(ev.slot, None)
        self._ready.pop(ev.slot, None)
        if ev.resumed:
            m.resumes += 1
            m.steps_redone += len(self._staged[ev.slot])
            self._staged[ev.slot].clear()
            return
        # Anything staged for a slot that will not resume is real data that cannot be
        # re-done; keep it and close the episode with the loss recorded.
        self._commit(ev.slot)
        if ev.lost_episode:
            # An episode given up before its first step still gets an index row, or its
            # number would be missing without a trace.
            ep = self._episode[ev.slot] or self._open_episode(ev.slot, ev.episode_index)
            self._end_episode(ev.slot, ep, "hang" if ev.hung else "crash")
            m.episodes_lost += 1

    # -- trajectory bookkeeping --------------------------------------------------------

    def _commit(self, slot: int) -> None:
        staged = self._staged[slot]
        if not staged:
            return
        self._staged[slot] = []
        for t in staged:
            self._commit_one(slot, t)

    def _open_episode(self, slot: int, episode_index: int) -> _Episode:
        first_row = self.writer.rows if self.writer is not None else 0
        ep = _Episode(self._next_episode_id, episode_index, first_row)
        self._next_episode_id += 1
        self._episode[slot] = ep
        return ep

    def _commit_one(self, slot: int, t: Transition) -> None:
        ep = self._episode[slot]
        if ep is None or ep.episode_index != t.episode_index:
            if ep is not None:
                self._end_episode(slot, ep, "incomplete")
                self.metrics.episodes_incomplete += 1
            ep = self._open_episode(slot, t.episode_index)
        if self.writer is not None:
            self.writer.append(t, ep.episode_id)
        ep.length += 1
        ep.episode_return += t.reward
        self._committed += 1
        self.metrics.env_steps += 1
        if t.done:
            self._end_episode(slot, ep, "terminated" if t.terminated else "truncated")
            self.metrics.episodes_completed += 1

    def _end_episode(self, slot: int, ep: _Episode, reason: str) -> None:
        if self.writer is not None:
            self.writer.end_episode(
                episode_id=ep.episode_id,
                env_id=slot,
                episode_index=ep.episode_index,
                first_row=ep.first_row,
                length=ep.length,
                episode_return=ep.episode_return,
                end_reason=reason,
            )
        self._episode[slot] = None

    def _finish(self) -> None:
        # Staged steps at shutdown are real; nothing will resume past them, so keep them.
        for slot in range(self.pool.num_envs):
            self._commit(slot)
        for slot, ep in enumerate(self._episode):
            if ep is not None:
                self._end_episode(slot, ep, "incomplete")
                self.metrics.episodes_incomplete += 1
        if self.writer is not None:
            self.writer.close()
