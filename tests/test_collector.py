"""End-to-end collections, with and without injected crashes."""

import time
from functools import partial

import numpy as np
import pytest

from doubles import LinearPolicy, make_counter_env, make_trap_env, make_unpicklable_env
from rollout.collector import Collector
from rollout.envs import make_gym_env
from rollout.faults import FaultConfig
from rollout.pool import Crashed, EnvPool, space_shape_dtype
from rollout.replay import ReplayReader, ReplayWriter
from rollout.rule import AdaptiveRule, FixedRule
from rollout.verify import verify_replay

FIELDS = ("obs", "next_obs", "action", "reward", "terminated", "truncated", "step")


def collect(
    path, make_env, *, steps, num_envs=2, policy=None, pool_args=None, rule_all=False, rule=None
):
    if rule_all:
        rule = FixedRule(num_envs, None)
    with EnvPool(make_env, num_envs, seed=7, **(pool_args or {})) as pool:
        obs = space_shape_dtype(pool.observation_space)
        writer = ReplayWriter(path, *obs, *space_shape_dtype(pool.action_space), chunk_steps=64)
        policy = policy or LinearPolicy(obs[0][0], int(pool.action_space.n))
        metrics = Collector(pool, policy, writer, total_steps=steps, rule=rule).run()
    report = verify_replay(path)
    assert report.ok, report
    return metrics, ReplayReader(path).episodes()


def assert_no_gaps(episodes) -> None:
    for e in episodes:
        assert e["step"].tolist() == list(range(len(e["step"])))
        assert e["index"]["length"] == len(e["step"])
        assert e["index"]["return"] == pytest.approx(float(e["reward"].sum()))
        np.testing.assert_array_equal(e["next_obs"][:-1], e["obs"][1:])
        assert not (e["terminated"] | e["truncated"])[:-1].any()


def finished(episodes):
    return {
        (int(e["env_id"][0]), int(e["episode_index"][0])): e
        for e in episodes
        if e["index"]["end_reason"] != "incomplete"
    }


def assert_same_episodes(a, b, *, at_least: int) -> None:
    common = a.keys() & b.keys()
    assert len(common) >= at_least
    for key in common:
        for name in FIELDS:
            np.testing.assert_array_equal(a[key][name], b[key][name], err_msg=f"{key} {name}")


@pytest.mark.parametrize("checkpoint_every", [1, 7])
def test_crashes_do_not_change_the_collected_episodes(tmp_path, checkpoint_every) -> None:
    make_env = partial(make_gym_env, "CartPole-v1")
    _, clean = collect(tmp_path / "clean", make_env, steps=200, num_envs=1)
    metrics, crashed = collect(
        tmp_path / "crashed",
        make_env,
        steps=200,
        num_envs=1,
        pool_args={
            "fault": FaultConfig(crash_at_steps=(20, 33)),
            "checkpoint_every": checkpoint_every,
        },
    )
    assert metrics.crashes == metrics.resumes == 2
    assert metrics.episodes_lost == 0
    assert (metrics.steps_redone > 0) == (checkpoint_every > 1)
    assert_no_gaps(crashed)
    a, b = finished(clean), finished(crashed)
    assert_same_episodes(a, b, at_least=max(len(a), len(b)))


def test_random_crashes_across_environments_leave_no_gaps(tmp_path) -> None:
    make_env = partial(make_gym_env, "CartPole-v1")
    _, clean = collect(tmp_path / "clean", make_env, steps=450, num_envs=3)
    metrics, crashed = collect(
        tmp_path / "crashed",
        make_env,
        steps=450,
        num_envs=3,
        pool_args={"fault": FaultConfig(crash_prob=0.01), "checkpoint_every": 4},
    )
    assert metrics.crashes == metrics.resumes > 0
    assert_no_gaps(crashed)
    assert_same_episodes(finished(clean), finished(crashed), at_least=3)


@pytest.mark.parametrize("checkpoint_every", [1, 5])
def test_a_shared_worker_resumes_every_environment_it_hosts(tmp_path, checkpoint_every) -> None:
    make_env = partial(make_gym_env, "CartPole-v1")
    _, clean = collect(tmp_path / "clean", make_env, steps=400, num_envs=4)
    fault = FaultConfig(crash_at_steps=(12, 21), crash_slots=(1,))
    metrics, crashed = collect(
        tmp_path / "crashed",
        make_env,
        steps=400,
        num_envs=4,
        rule_all=True,
        pool_args={
            "fault": fault,
            "envs_per_worker": 4,
            "checkpoint_every": checkpoint_every,
        },
    )
    assert (metrics.crashes, metrics.resumes, metrics.episodes_lost) == (2, 8, 0)
    assert_no_gaps(crashed)
    assert_same_episodes(finished(clean), finished(crashed), at_least=4)


def test_an_episode_that_cannot_resume_is_recorded_as_lost(tmp_path) -> None:
    metrics, episodes = collect(
        tmp_path / "r",
        partial(make_unpicklable_env, length=10),
        steps=60,
        rule_all=True,
        pool_args={"fault": FaultConfig(crash_at_steps=(14,), crash_slots=(0,))},
    )
    assert (metrics.crashes, metrics.resumes, metrics.episodes_lost) == (1, 0, 1)
    assert_no_gaps(episodes)
    lost = [e["index"] for e in episodes if e["index"]["end_reason"] == "crash"]
    assert [(e["env_id"], e["episode_index"], e["length"]) for e in lost] == [(0, 1, 4)]
    indexes = [e["index"]["episode_index"] for e in episodes if e["index"]["env_id"] == 0]
    assert indexes == list(range(len(indexes)))


def test_waiting_for_everyone_gives_full_batches(tmp_path) -> None:
    policy = LinearPolicy(3, 2)
    collect(
        tmp_path / "r",
        make_counter_env,
        steps=60,
        policy=policy,
        rule_all=True,
    )
    assert set(policy.batch_sizes) == {2}


def test_max_wait_releases_a_partial_batch(tmp_path) -> None:
    # The slow environment takes 0.38 s per step and the fast one 0.02 s.
    policy = LinearPolicy(3, 2)
    _metrics, episodes = collect(
        tmp_path / "r",
        make_counter_env,
        steps=30,
        policy=policy,
        rule=FixedRule(2, 0.01),
        pool_args={"fault": FaultConfig(delay_mean=0.2, delay_skew=19.0)},
    )
    rows = [sum(len(e["step"]) for e in episodes if e["env_id"][0] == i) for i in (0, 1)]
    assert rows[0] > 3 * rows[1]
    assert 1 in policy.batch_sizes


def test_a_restart_does_not_hold_up_the_other_environments(monkeypatch) -> None:
    fault = FaultConfig(crash_at_steps=(2,), crash_slots=(0,))
    with EnvPool(partial(make_counter_env, length=10_000), 2, fault=fault, spares=0) as pool:
        launch = pool._launch
        others_stepped = None
        ready = 0
        while ready < 2:
            ready += len(pool.wait(1.0))
        monkeypatch.setattr(pool, "_launch", lambda: (time.sleep(2.0), launch())[1])
        pool.step([0, 1], np.zeros(2, np.int64))
        steps_during_restart = 0
        crashed = False
        while others_stepped is None:
            for ev in pool.wait(1.0):
                if isinstance(ev, Crashed):
                    crashed = True
                elif ev.slot == 0 and crashed:
                    others_stepped = steps_during_restart
                else:
                    steps_during_restart += crashed
                    pool.step([ev.slot], np.zeros(1, np.int64))
    assert others_stepped > 100


@pytest.mark.parametrize("envs_per_worker", [1, 2])
def test_a_hung_environment_resumes_without_changing_its_episodes(tmp_path, envs_per_worker):
    make_env = partial(make_gym_env, "CartPole-v1")
    _, clean = collect(tmp_path / "clean", make_env, steps=160, rule_all=True)
    metrics, hung = collect(
        tmp_path / "hung",
        make_env,
        steps=160,
        rule_all=True,
        pool_args={
            "fault": FaultConfig(hang_at_steps=(10,), crash_slots=(1,)),
            "step_timeout": 1.0,
            "envs_per_worker": envs_per_worker,
        },
    )
    assert (metrics.crashes, metrics.hangs, metrics.episodes_lost) == (1, 1, 0)
    assert metrics.resumes == envs_per_worker
    assert_no_gaps(hung)
    assert_same_episodes(finished(clean), finished(hung), at_least=2)


@pytest.mark.parametrize("checkpoint_every", [1, 3])
def test_an_episode_that_always_crashes_is_given_up(tmp_path, checkpoint_every) -> None:
    metrics, episodes = collect(
        tmp_path / "r",
        make_trap_env,
        steps=60,
        num_envs=1,
        pool_args={"checkpoint_every": checkpoint_every},
    )
    assert_no_gaps(episodes)
    assert metrics.episodes_lost >= 2
    assert metrics.crashes == 3 * metrics.episodes_lost
    lengths = {e["index"]["end_reason"]: len(e["step"]) for e in episodes}
    assert (lengths["crash"], lengths["terminated"]) == (5, 10)
    indexes = [e["index"]["episode_index"] for e in episodes]
    assert indexes == list(range(len(indexes)))


def test_the_adaptive_rule_learns_step_times_and_policy_cost(tmp_path) -> None:
    rule = AdaptiveRule()
    policy = LinearPolicy(3, 2, seconds=0.004)
    collect(
        tmp_path / "r",
        make_counter_env,
        steps=150,
        policy=policy,
        rule=rule,
        pool_args={"fault": FaultConfig(delay_mean=0.03, delay_skew=5.0)},
    )
    fixed, per_item = rule.cost.fit()
    assert 0.004 <= fixed + per_item < 0.012
    assert rule.remaining(1, 0.0) > 2 * rule.remaining(0, 0.0) > 0.02
