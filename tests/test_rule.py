"""The batching rules as pure logic, on an event queue instead of processes."""

import heapq
import itertools
import math
import random

import pytest

from rollout.rule import AdaptiveRule, FixedRule, PolicyCost


def run_queue(rule, *, skew, batch_ms, jitter=0.5, envs=16, step_ms=5.0, seconds=3.0) -> float:
    """Steps per second of ``rule`` with lognormal step times and a serial policy."""
    rng = random.Random(0)
    means = [skew ** (i / (envs - 1)) for i in range(envs)]
    means = [step_ms / 1000 * m * envs / sum(means) for m in means]
    ready, pending = dict.fromkeys(range(envs), 0.0), {}
    finishing: list[tuple[float, int]] = []
    now, steps = 0.0, 0
    while now < seconds:
        opened = now
        while True:
            while finishing and finishing[0][0] <= now:
                at, i = heapq.heappop(finishing)
                ready[i] = at
                rule.observe_step(i, at - pending.pop(i))
            if ready:
                size, wait = rule.plan(ready, pending, now, now - opened)
                fire_at = math.inf if wait is None else min(ready.values()) + wait
                if len(ready) >= size or not pending or now >= fire_at - 1e-9:
                    break
                now = min(finishing[0][0], fire_at)
            else:
                now = finishing[0][0]
        busy = batch_ms / 1000 + 2e-5 * len(ready)
        now += busy
        steps += len(ready)
        rule.observe_batch(len(ready), busy)
        for i in ready:
            took = means[i] * math.exp(rng.gauss(-jitter * jitter / 2, jitter))
            pending[i] = now
            heapq.heappush(finishing, (now + took, i))
        ready = {}
    return steps / now


@pytest.mark.parametrize(("skew", "batch_ms"), [(1, 1), (4, 3), (16, 1), (16, 10)])
def test_adaptive_keeps_up_with_the_best_fixed_setting(skew, batch_ms) -> None:
    grid = itertools.product((1, 4, 8, 12, 16), (0.0, 0.001, 0.005, 0.02))
    best = max(run_queue(FixedRule(*g), skew=skew, batch_ms=batch_ms) for g in grid)
    assert run_queue(AdaptiveRule(), skew=skew, batch_ms=batch_ms) > 0.95 * best


def test_adaptive_beats_running_at_once_when_the_policy_is_slow() -> None:
    at_once = run_queue(FixedRule(1, 0.0), skew=16, batch_ms=10)
    assert run_queue(AdaptiveRule(), skew=16, batch_ms=10) > 1.08 * at_once


def test_adaptive_waits_for_an_arrival_that_is_about_to_happen() -> None:
    rule = AdaptiveRule()
    for _ in range(50):
        rule.observe_batch(2, 0.010)
        rule.observe_step(1, 0.005)
        rule.observe_step(2, 0.500)
    # Slot 1 is due in 1 ms, a batch takes 10 ms, slot 2 is far away.
    size, wait = rule.plan({0: 1.0}, {1: 0.996, 2: 0.996}, 1.0, 0.0)
    assert size == 2
    assert wait == pytest.approx(0.001)


def test_adaptive_does_not_wait_for_a_distant_arrival() -> None:
    rule = AdaptiveRule()
    for _ in range(50):
        rule.observe_batch(2, 0.001)
        rule.observe_step(1, 0.500)
    assert rule.plan({0: 1.0}, {1: 0.9}, 1.0, 0.0) == (1, 0.0)


def test_adaptive_stops_holding_after_one_batch_time() -> None:
    rule = AdaptiveRule()
    for i in range(50):
        rule.observe_batch(2, 0.010)
        rule.observe_step(1, 0.002 if i % 2 else 0.010)
    ready, overdue = {0: 1.0}, {1: 0.9}
    assert rule.plan(ready, overdue, 1.0, 0.0)[0] == 2
    assert rule.plan(ready, overdue, 1.0, 0.0095)[0] == 1


def test_adaptive_runs_at_once_before_it_has_measured_anything() -> None:
    size, wait = AdaptiveRule().plan({0: 1.0}, {1: 1.0}, 1.2, 0.0)
    assert size == 1 or wait == pytest.approx(0.2)


def test_policy_cost_recovers_both_parts() -> None:
    cost = PolicyCost()
    rng = random.Random(1)
    for _ in range(500):
        size = rng.randint(1, 16)
        cost.add(size, 0.002 + 0.0001 * size + rng.gauss(0, 1e-5))
    fixed, per_item = cost.fit()
    assert fixed == pytest.approx(0.002, rel=0.05)
    assert per_item == pytest.approx(0.0001, rel=0.05)


def test_policy_cost_is_never_negative() -> None:
    cost = PolicyCost()
    for size, seconds in [(1, 0.004), (8, 0.001), (2, 0.004), (7, 0.001)]:
        cost.add(size, seconds)
    fixed, per_item = cost.fit()
    assert fixed > 0
    assert per_item == 0.0
