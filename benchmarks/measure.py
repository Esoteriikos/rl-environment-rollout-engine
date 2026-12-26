"""Measurements of the environment side of the engine, on Linux.

    uv run python benchmarks/measure.py rule --out results/rule-0.csv

The policy is a stand-in that keeps the collector's thread busy for a set time per batch,
so its cost is a variable of the experiment. Delays, crashes and hangs are injected by
``rollout.faults``. ``rollout compare`` measures with a real network on a GPU.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import gymnasium as gym

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from doubles import LinearPolicy
from rollout.collector import Collector
from rollout.compare import run_async_vector_env, run_engine
from rollout.envs import make_gym_env
from rollout.faults import FaultConfig
from rollout.metrics import Metrics
from rollout.pool import EnvPool, space_shape_dtype
from rollout.replay import ReplayWriter
from rollout.rule import AdaptiveRule, FixedRule
from rollout.verify import verify_replay

Row = dict[str, Any]
CARTPOLE = partial(make_gym_env, "CartPole-v1")
PER_ITEM = 2e-5


class NotPicklable(gym.Wrapper):
    """An environment that cannot be checkpointed."""

    def __getstate__(self) -> dict[str, Any]:
        raise TypeError("this environment cannot be pickled")


def make_not_picklable() -> gym.Env:
    return NotPicklable(CARTPOLE())


def policy(batch_ms: float) -> LinearPolicy:
    return LinearPolicy(4, 2, seconds=batch_ms / 1000, per_item=PER_ITEM)


def numbers(m: Metrics) -> Row:
    return {
        "steps_per_second": round(m.steps_per_second, 1),
        "policy_busy": round(m.policy_utilisation, 4),
        "mean_batch": round(m.mean_batch_size, 2),
        "wait_p50_ms": round(m.waits.percentile(50) * 1000, 3),
        "wait_p99_ms": round(m.waits.percentile(99) * 1000, 3),
        "wait_max_ms": round(m.waits.max * 1000, 1),
        "seconds": round(m.wall_time, 2),
    }


def memory_mb() -> tuple[float, float]:
    """Proportional memory of this process, and of its children together."""

    def pss(pid: str) -> float:
        try:
            text = Path(f"/proc/{pid}/smaps_rollup").read_text()
        except OSError:  # it exited meanwhile
            return 0.0
        return next(int(line.split()[1]) for line in text.splitlines() if "Pss:" in line) / 1024

    me = str(os.getpid())
    children: list[str] = []
    for task in Path(f"/proc/{me}/task").iterdir():
        try:
            children += (task / "children").read_text().split()
        except OSError:
            continue
    return pss(me), sum(map(pss, children))


def descriptors() -> int:
    return len(os.listdir("/proc/self/fd"))


def rule(args: argparse.Namespace) -> Iterator[Row]:
    """The adaptive rule against fixed ones and against AsyncVectorEnv."""
    n = 16
    for batch_ms in (1.0, 4.0, 10.0):
        for skew in (1.0, 4.0, 16.0):
            fault = FaultConfig(delay_mean=0.005, delay_skew=skew, delay_jitter=0.5)
            common: Row = {"fault": fault, "seconds": args.seconds, "seed": args.seed}
            for name, batch_rule in {
                "AsyncVectorEnv": None,
                "wait for all": FixedRule(n, None),
                "run at once": FixedRule(1, 0.0),
                "half or 5 ms": FixedRule(n // 2, 0.005),
                "adaptive": AdaptiveRule(),
            }.items():
                if batch_rule is None:
                    m = run_async_vector_env(CARTPOLE, n, policy(batch_ms), **common)
                else:
                    m = run_engine(CARTPOLE, n, policy(batch_ms), rule=batch_rule, **common)
                yield {"batch_ms": batch_ms, "skew": skew, "rule": name, **numbers(m)}


def fast(args: argparse.Namespace) -> Iterator[Row]:
    """Environments with no added delay, where lockstep has little to wait for."""
    n = 16
    for batch_ms in (0.2, 1.0):
        common: Row = {"fault": FaultConfig(), "seconds": args.seconds, "seed": args.seed}
        m = run_async_vector_env(CARTPOLE, n, policy(batch_ms), **common)
        yield {
            "batch_ms": batch_ms,
            "collector": "AsyncVectorEnv",
            "envs_per_worker": 1,
            "checkpoint_every": "none",
            **numbers(m),
        }
        for per_worker, every in ((1, 1), (1, 16), (4, 1), (4, 16)):
            m = run_engine(
                CARTPOLE,
                n,
                policy(batch_ms),
                envs_per_worker=per_worker,
                checkpoint_every=every,
                **common,
            )
            yield {
                "batch_ms": batch_ms,
                "collector": "engine",
                "envs_per_worker": per_worker,
                "checkpoint_every": every,
                **numbers(m),
            }


def workers(args: argparse.Namespace) -> Iterator[Row]:
    """How many environments to put in one process."""
    n = 32
    for delay_ms in (0.0, 5.0):
        for per_worker in (1, 2, 4, 8, 16):
            fault = FaultConfig(delay_mean=delay_ms / 1000, delay_jitter=0.5)
            with EnvPool(
                CARTPOLE, n, fault=fault, seed=args.seed, envs_per_worker=per_worker
            ) as pool:
                collector = Collector(
                    pool, policy(1.0), total_steps=2**62, max_seconds=args.seconds
                )
                m = collector.run()
                own, children = memory_mb()
            yield {
                "delay_ms": delay_ms,
                "envs_per_worker": per_worker,
                "processes": n // per_worker + 1,
                "workers_memory_mb": round(children),
                "collector_memory_mb": round(own),
                **numbers(m),
            }


def timeout(args: argparse.Namespace) -> Iterator[Row]:
    """What a step time limit saves when some steps never return."""
    fault = FaultConfig(delay_mean=0.005, delay_jitter=0.5, hang_prob=0.002)
    for limit in (None, 2.0, 0.5, 0.1):
        m = run_engine(
            CARTPOLE,
            8,
            policy(1.0),
            fault=fault,
            seconds=3 * args.seconds,
            seed=args.seed,
            step_timeout=limit,
            spares=2,
        )
        yield {"step_timeout_s": limit or "none", "hangs_ended": m.hangs, **numbers(m)}


def checkpoint(args: argparse.Namespace) -> Iterator[Row]:
    """The price of a checkpoint per step, and of taking them less often."""
    for every in (1, 4, 16, 64):
        for crash_prob in (0.0, 0.0002):
            m = run_engine(
                CARTPOLE,
                16,
                policy(1.0),
                fault=FaultConfig(crash_prob=crash_prob),
                seconds=args.seconds,
                seed=args.seed,
                checkpoint_every=every,
                envs_per_worker=4,
                spares=2,
            )
            yield {
                "checkpoint_every": every,
                "crash_prob": crash_prob,
                "crashes": m.crashes,
                "steps_redone": m.steps_redone,
                **numbers(m),
            }


def limits(args: argparse.Namespace) -> Iterator[Row]:
    """How far one machine goes: start-up, memory and file descriptors by size."""
    for n in (16, 64, 128, 256):
        for per_worker in (1, 8):
            fault = FaultConfig(delay_mean=0.02, delay_skew=4.0, delay_jitter=0.5)
            with EnvPool(
                CARTPOLE, n, fault=fault, seed=args.seed, envs_per_worker=per_worker
            ) as pool:
                m = Collector(pool, policy(1.0), total_steps=2**62, max_seconds=args.seconds).run()
                own, children = memory_mb()
                open_files = descriptors()
            yield {
                "num_envs": n,
                "envs_per_worker": per_worker,
                "startup_s": round(m.startup_time, 1),
                "collector_descriptors": open_files,
                "collector_memory_mb": round(own),
                "workers_memory_mb": round(children),
                **numbers(m),
            }


SOAKS: dict[str, Row] = {
    "resume": {"crash_prob": 1e-4, "hang_prob": 2e-5},
    "crash-storm": {"crash_prob": 2e-3, "hang_prob": 0.0},
    "restart-with-loss": {"crash_prob": 1e-4, "hang_prob": 2e-5, "make_env": make_not_picklable},
}


def soak(args: argparse.Namespace) -> Row:
    """A long run with crashes, hangs and skew, then a check of everything it wrote."""
    setup = dict(SOAKS[args.scenario])
    make_env = setup.pop("make_env", CARTPOLE)
    fault = FaultConfig(delay_mean=0.004, delay_skew=16.0, delay_jitter=1.0, **setup)
    samples: list[Row] = []
    done = threading.Event()
    with tempfile.TemporaryDirectory() as tmp:
        with EnvPool(
            make_env,
            16,
            fault=fault,
            seed=args.seed,
            envs_per_worker=2,
            checkpoint_every=4,
            step_timeout=1.0,
            spares=2,
        ) as pool:
            writer = ReplayWriter(
                Path(tmp) / "replay",
                *space_shape_dtype(pool.observation_space),
                *space_shape_dtype(pool.action_space),
            )
            collector = Collector(
                pool, policy(1.0), writer, total_steps=2**62, max_seconds=60 * args.minutes
            )
            started = time.monotonic()

            def watch() -> None:
                while not done.wait(10):
                    own, children = memory_mb()
                    samples.append(
                        {
                            "minute": round((time.monotonic() - started) / 60, 2),
                            "env_steps": collector.metrics.env_steps,
                            "crashes": collector.metrics.crashes,
                            "descriptors": descriptors(),
                            "collector_memory_mb": round(own, 1),
                            "workers_memory_mb": round(children, 1),
                        }
                    )

            watcher = threading.Thread(target=watch)
            watcher.start()
            try:
                m = collector.run()
            finally:
                done.set()
                watcher.join()
        report = verify_replay(Path(tmp) / "replay")
    print(m.table(), report, sep="\n\n")
    write(args.out.with_suffix(".csv"), samples)
    return {
        "scenario": args.scenario,
        "minutes": args.minutes,
        **setup,
        **m.to_dict(),
        "replay_rows": report.rows,
        "replay_episodes": report.episodes,
        "replay_end_reasons": dict(report.end_reasons),
        "replay_problems": report.problems,
        **machine(),
    }


def machine() -> Row:
    model = next(
        (
            line.split(":")[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.processor(),
    )
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=False
    )
    return {
        "cpu": model,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gymnasium": gym.__version__,
        "commit": commit.stdout.strip(),
    }


def write(path: Path, rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    tables = {f.__name__: f for f in (rule, fast, workers, timeout, checkpoint, limits)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=[*tables, "soak"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=5.0, help="collection time per row")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scenario", choices=list(SOAKS), default="resume")
    parser.add_argument("--minutes", type=float, default=20.0, help="length of a soak")
    args = parser.parse_args()

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    print(f"open file limit: soft {soft}, hard {hard}")
    if args.what == "soak":
        result = soak(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        sys.exit(1 if result["replay_problems"] else 0)
    where = machine()
    rows: list[Row] = []
    for row in tables[args.what](args):
        print(row, flush=True)
        rows.append({**row, "seed": args.seed, **where})
        write(args.out, rows)


if __name__ == "__main__":
    main()
