from functools import partial

import numpy as np
import pytest

from doubles import make_counter_env, make_unpicklable_env
from rollout.faults import FaultConfig
from rollout.pool import Crashed, EnvPool, Ready


def collect_ready(pool: EnvPool, n: int, timeout: float = 30.0):
    """Wait until ``n`` Ready events have arrived; return (ready, crashed)."""
    ready: list[Ready] = []
    crashed: list[Crashed] = []
    import time

    deadline = time.monotonic() + timeout
    while len(ready) < n:
        assert time.monotonic() < deadline, "timed out waiting for workers"
        for ev in pool.wait(1.0):
            (ready if isinstance(ev, Ready) else crashed).append(ev)  # type: ignore[arg-type]
    return ready, crashed


def lockstep(pool: EnvPool, steps: int, action_fn=lambda obs: (obs[:, 0] % 2).astype(np.int64)):
    """Step all environments together ``steps`` times; return records and crashes."""
    records, crashes = [], []
    ready, crashed = collect_ready(pool, pool.num_envs)
    crashes += crashed
    for _ in range(steps):
        slots = [r.slot for r in ready]
        obs = pool.observations(slots)
        pool.step(slots, action_fn(obs))
        ready, crashed = collect_ready(pool, len(slots))
        crashes += crashed
        records += [r.record for r in ready if r.record.kind == "step"]
        # A resumed worker sends a "ready" record; it still wants an action.
    return records, crashes


def test_pool_steps_counter_env_and_reports_episode_ends() -> None:
    with EnvPool(partial(make_counter_env, length=5), num_envs=3, seed=1) as pool:
        records, crashes = lockstep(pool, 12)
    assert not crashes
    by_slot = {}
    for r in records:
        by_slot.setdefault(r.slot, []).append(r)
    for recs in by_slot.values():
        assert len(recs) == 12
        assert [r.step_in_episode for r in recs] == [0, 1, 2, 3, 4] * 2 + [0, 1]
        assert [r.terminated for r in recs] == ([False] * 4 + [True]) * 2 + [False, False]
        # The action rule (step % 2) earns reward 1 on every step.
        assert all(r.reward == 1.0 for r in recs)
        assert [r.episode_index for r in recs] == [0] * 5 + [1] * 5 + [2] * 2


@pytest.mark.parametrize("kind", ["hard", "soft"])
def test_crash_resumes_from_checkpoint(kind: str) -> None:
    fault = FaultConfig(crash_kind=kind, crash_at_steps=(5,), crash_slots=(1,))
    with EnvPool(partial(make_counter_env, length=50), num_envs=2, fault=fault, seed=3) as pool:
        ready, _ = collect_ready(pool, 2)
        crashes: list[Crashed] = []
        seen_ready_after_crash = None
        for _ in range(8):
            slots = [r.slot for r in ready]
            pool.step(slots, np.zeros(len(slots), dtype=np.int64))
            ready, crashed = collect_ready(pool, len(slots))
            crashes += crashed
            for r in ready:
                if r.record.kind == "ready":
                    seen_ready_after_crash = r
                    # The observation in shared memory is the checkpointed one: counter 5.
                    assert pool.observations([1])[0, 0] == 5
        assert len(crashes) == 1
        assert crashes[0].slot == 1 and crashes[0].resumed and not crashes[0].lost_episode
        assert seen_ready_after_crash is not None
        rec = seen_ready_after_crash.record
        assert rec.episode_index == 0 and rec.step_in_episode == 5
        assert pool.crashes == 1 and pool.resumes == 1


def test_checkpoint_every_three_resumes_at_last_checkpoint() -> None:
    fault = FaultConfig(crash_at_steps=(5,), crash_slots=(0,))
    with EnvPool(
        partial(make_counter_env, length=50), num_envs=1, fault=fault, seed=3, checkpoint_every=3
    ) as pool:
        ready, _ = collect_ready(pool, 1)
        resumed_at = None
        for _ in range(8):
            pool.step([0], np.zeros(1, dtype=np.int64))
            ready, _ = collect_ready(pool, 1)
            if ready[0].record.kind == "ready":
                resumed_at = ready[0].record.step_in_episode
        assert resumed_at == 3


def test_unpicklable_env_restarts_with_loss() -> None:
    fault = FaultConfig(crash_at_steps=(4,), crash_slots=(0,))
    with EnvPool(partial(make_unpicklable_env, length=50), num_envs=1, fault=fault, seed=3) as pool:
        ready, _ = collect_ready(pool, 1)
        assert ready[0].record.checkpointable is False
        crashes: list[Crashed] = []
        new_ready = None
        for _ in range(6):
            pool.step([0], np.zeros(1, dtype=np.int64))
            ready, crashed = collect_ready(pool, 1)
            crashes += crashed
            if ready[0].record.kind == "ready":
                new_ready = ready[0].record
        assert len(crashes) == 1
        assert not crashes[0].resumed and crashes[0].lost_episode
        assert crashes[0].episode_index == 0
        assert new_ready is not None and new_ready.episode_index == 1
        assert new_ready.step_in_episode == 0


def test_second_life_can_crash_again_on_schedule() -> None:
    fault = FaultConfig(crash_at_steps=(2, 3), crash_slots=(0,))
    with EnvPool(partial(make_counter_env, length=50), num_envs=1, fault=fault, seed=3) as pool:
        ready, _ = collect_ready(pool, 1)
        crashes = 0
        steps_done = 0
        while steps_done < 12:
            pool.step([0], np.zeros(1, dtype=np.int64))
            ready, crashed = collect_ready(pool, 1)
            crashes += len(crashed)
            steps_done += sum(r.record.kind == "step" for r in ready)
        assert crashes == 2
        assert pool.observations([0])[0, 0] == 12


def test_gives_up_after_repeated_failures() -> None:
    fault = FaultConfig(crash_at_steps=(0,) * 20, crash_slots=(0,))
    pool = EnvPool(
        partial(make_counter_env), num_envs=1, fault=fault, seed=0, max_failures_without_progress=3
    )
    pool.start()
    try:
        collect_ready(pool, 1)
        with pytest.raises(RuntimeError, match="giving up"):
            for _ in range(10):
                pool.step([0], np.zeros(1, dtype=np.int64))
                collect_ready(pool, 1)
    finally:
        pool.close()


def test_a_worker_is_split_over_the_environments_that_are_left() -> None:
    with EnvPool(partial(make_counter_env, length=5), 5, envs_per_worker=2, spares=0) as pool:
        records, crashes = lockstep(pool, 6)
        assert [w.slots for w in pool._workers] == [(0, 1), (2, 3), (4,)]
    assert not crashes
    assert sorted(r.slot for r in records) == sorted(list(range(5)) * 6)


def test_only_the_environment_that_was_running_is_at_fault() -> None:
    fault = FaultConfig(crash_at_steps=(3,), crash_slots=(1,))
    with EnvPool(partial(make_counter_env, length=50), 3, fault=fault, envs_per_worker=3) as pool:
        _, crashes = lockstep(pool, 6)
    assert [(c.slot, c.at_fault, c.resumed) for c in crashes] == [
        (0, False, True),
        (1, True, True),
        (2, False, True),
    ]
    assert (pool.crashes, pool.resumes) == (1, 3)


def test_a_worker_killed_from_outside_is_replaced() -> None:
    with EnvPool(partial(make_counter_env, length=50), 2) as pool:
        collect_ready(pool, 2)
        pool._workers[0].process.kill()
        ready, crashes = collect_ready(pool, 1)
        assert [(c.slot, c.resumed) for c in crashes] == [(0, True)]
        assert ready[0].slot == 0


def test_slow_but_working_environments_are_left_alone() -> None:
    # Three environments of 0.3 s each share a worker: 0.9 s per round, 0.6 s per step allowed.
    fault = FaultConfig(delay_mean=0.3)
    with EnvPool(
        partial(make_counter_env, length=50), 3, fault=fault, envs_per_worker=3, step_timeout=0.6
    ) as pool:
        _, crashes = lockstep(pool, 3)
    assert not crashes
