"""Measure this engine against Gymnasium's ``AsyncVectorEnv`` on the same environments.

Three ways to feed one policy, for each ratio between the slowest and fastest
environment:

- ``async_vector_env``: Gymnasium's lockstep vector environment, the baseline.
- ``engine_lockstep``: this engine told to wait for every environment. The gap to the
  baseline is the cost of this engine's checkpoints and bookkeeping.
- ``engine``: this engine with its batching rule. The gap to ``engine_lockstep`` is
  what the rule brings.

No mode writes trajectories, and the added delay per step averages the same at every ratio.
"""

from __future__ import annotations

import csv
import time
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, AutoresetMode

from rollout.collector import Collector
from rollout.faults import FaultConfig, FaultyEnv
from rollout.metrics import Metrics
from rollout.pool import EnvPool
from rollout.worker import episode_seed

if TYPE_CHECKING:
    from rollout.policy import Policy

MODES = ("async_vector_env", "engine_lockstep", "engine")
NO_STEP_LIMIT = 2**62


def make_slowed_env(
    make_env: Callable[[], gym.Env], fault: FaultConfig, slot: int, num_envs: int, seed: int
) -> gym.Env:
    return FaultyEnv(make_env(), fault, slot, num_envs, seed)


def run_async_vector_env(
    make_env: Callable[[], gym.Env],
    num_envs: int,
    policy: Policy,
    *,
    fault: FaultConfig,
    seconds: float,
    seed: int = 0,
) -> Metrics:
    """The loop most training scripts use: act on every observation, step everything."""
    fns = [partial(make_slowed_env, make_env, fault, i, num_envs, seed) for i in range(num_envs)]
    m = Metrics(num_envs=num_envs, min_batch=num_envs, max_wait=None)
    t0 = time.perf_counter()
    envs = AsyncVectorEnv(fns, context="spawn", autoreset_mode=AutoresetMode.SAME_STEP)
    ok = False
    try:
        obs, _ = envs.reset(seed=[episode_seed(seed, i, 0) for i in range(num_envs)])
        policy.act(obs)  # the first call pays for device set-up
        start = free_at = time.perf_counter()
        m.startup_time = start - t0
        while free_at - start < seconds:
            begin = time.perf_counter()
            m.waits.append(begin - free_at)
            m.learner_wait_time += begin - free_at
            actions = policy.act(obs)
            free_at = time.perf_counter()
            m.policy_busy_time += free_at - begin
            m.batches += 1
            m.batch_sizes.append(num_envs)
            obs, _, terminated, truncated, _ = envs.step(actions)
            m.env_steps += num_envs
            m.episodes_completed += int((terminated | truncated).sum())
        m.wall_time = time.perf_counter() - start
        ok = True
    finally:
        envs.close(terminate=not ok)
    return m


def run_engine(
    make_env: Callable[[], gym.Env],
    num_envs: int,
    policy: Policy,
    *,
    fault: FaultConfig,
    seconds: float,
    seed: int = 0,
    min_batch: int,
    max_wait: float | None,
    checkpoint_every: int = 1,
) -> Metrics:
    with EnvPool(
        make_env, num_envs, fault=fault, seed=seed, checkpoint_every=checkpoint_every
    ) as pool:
        policy.act(pool.observations(range(num_envs)))
        return Collector(
            pool,
            policy,
            total_steps=NO_STEP_LIMIT,
            min_batch=min_batch,
            max_wait=max_wait,
            max_seconds=seconds,
        ).run()


def compare(
    make_env: Callable[[], gym.Env],
    num_envs: int,
    policy: Policy,
    *,
    skews: Sequence[float],
    delay_mean: float,
    delay_jitter: float,
    seconds: float,
    min_batch: int,
    max_wait: float | None,
    checkpoint_every: int = 1,
    repeats: int = 1,
) -> Iterator[dict[str, Any]]:
    for skew in skews:
        fault = FaultConfig(delay_mean=delay_mean, delay_skew=skew, delay_jitter=delay_jitter)
        for repeat in range(repeats):
            common: dict[str, Any] = {"fault": fault, "seconds": seconds, "seed": repeat}
            for mode in MODES:
                if mode == "async_vector_env":
                    m = run_async_vector_env(make_env, num_envs, policy, **common)
                else:
                    lockstep = mode == "engine_lockstep"
                    m = run_engine(
                        make_env,
                        num_envs,
                        policy,
                        min_batch=num_envs if lockstep else min_batch,
                        max_wait=None if lockstep else max_wait,
                        checkpoint_every=checkpoint_every,
                        **common,
                    )
                yield {
                    "mode": mode,
                    "skew": skew,
                    "repeat": repeat,
                    "num_envs": num_envs,
                    "min_batch": m.min_batch,
                    "max_wait_ms": "" if m.max_wait is None else m.max_wait * 1000,
                    "delay_mean_ms": delay_mean * 1000,
                    "delay_jitter": delay_jitter,
                    "seconds": round(m.wall_time, 3),
                    "env_steps": m.env_steps,
                    "steps_per_second": round(m.steps_per_second, 1),
                    "policy_utilisation": round(m.policy_utilisation, 4),
                    "learner_wait_seconds": round(m.learner_wait_time, 3),
                    "mean_batch": round(m.mean_batch_size, 2),
                }


def write_csv(path: str | Path, rows: Sequence[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
