"""What a learner cares about: steps per second, whether the policy was busy, how long
it waited, and how many episodes were lost."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


class Histogram:
    """Count, mean and maximum exactly, percentiles to about 1%, in constant memory.

    A run of a day takes hundreds of millions of samples, so they cannot be kept.
    """

    def __init__(self, width: float = 0.02) -> None:
        self._width = width  # of a bucket, in natural log units
        self._buckets: Counter[int | None] = Counter()  # None holds zero and below
        self.count = 0
        self.total = 0.0
        self.max = 0.0

    def add(self, value: float) -> None:
        self.count += 1
        self.total += value
        self.max = max(self.max, value)
        self._buckets[round(math.log(value) / self._width) if value > 0 else None] += 1

    @property
    def mean(self) -> float:
        return self.total / self.count if self.count else 0.0

    def percentile(self, q: float) -> float:
        left = q / 100 * self.count
        for bucket in sorted(self._buckets, key=lambda b: -math.inf if b is None else b):
            left -= self._buckets[bucket]
            if left <= 0:
                return 0.0 if bucket is None else min(math.exp(bucket * self._width), self.max)
        return self.max

    def summary(self) -> dict[str, float]:
        return {
            "count": self.count,
            "mean": self.mean,
            "p50": self.percentile(50),
            "p95": self.percentile(95),
            "p99": self.percentile(99),
            "max": self.max,
        }


@dataclass
class Metrics:
    num_envs: int = 0
    rule: str = ""
    startup_time: float = 0.0
    wall_time: float = 0.0
    env_steps: int = 0
    steps_redone: int = 0
    policy_busy_time: float = 0.0
    learner_wait_time: float = 0.0
    batches: int = 0
    batch_sizes: Histogram = field(default_factory=Histogram, repr=False)
    waits: Histogram = field(default_factory=Histogram, repr=False)
    env_step_times: Histogram = field(default_factory=Histogram, repr=False)
    episodes_completed: int = 0
    episodes_lost: int = 0
    episodes_incomplete: int = 0
    crashes: int = 0
    hangs: int = 0
    resumes: int = 0
    restart_latencies: Histogram = field(default_factory=Histogram, repr=False)

    @property
    def steps_per_second(self) -> float:
        return self.env_steps / self.wall_time if self.wall_time > 0 else 0.0

    @property
    def policy_utilisation(self) -> float:
        return self.policy_busy_time / self.wall_time if self.wall_time > 0 else 0.0

    @property
    def mean_batch_size(self) -> float:
        return self.batch_sizes.mean

    def to_dict(self) -> dict[str, Any]:
        d = {
            f.name: value
            for f in fields(self)
            if not isinstance(value := getattr(self, f.name), Histogram)
        }
        d.update(
            steps_per_second=self.steps_per_second,
            policy_utilisation=self.policy_utilisation,
            batch_size=self.batch_sizes.summary(),
            learner_wait=self.waits.summary(),
            env_step_time=self.env_step_times.summary(),
            restart_latency=self.restart_latencies.summary(),
        )
        return d

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def table(self) -> str:
        d = self.to_dict()
        rows = [
            ("environments", f"{self.num_envs}"),
            ("batch rule", self.rule),
            ("startup time", f"{self.startup_time:.2f} s"),
            ("collection time", f"{self.wall_time:.2f} s"),
            ("env steps", f"{self.env_steps}"),
            ("env steps / s", f"{self.steps_per_second:,.0f}"),
            ("policy utilisation", f"{100 * self.policy_utilisation:.1f} %"),
            ("batches", f"{self.batches}"),
            ("batch size mean / p50 / p95", _trip(d["batch_size"])),
            ("learner wait total", f"{self.learner_wait_time * 1000:.0f} ms"),
            ("learner wait per batch mean / p95 / max (ms)", _trip_ms(d["learner_wait"])),
            ("env step time mean / p95 / max (ms)", _trip_ms(d["env_step_time"])),
            ("episodes completed", f"{self.episodes_completed}"),
            ("episodes lost", f"{self.episodes_lost}"),
            ("episodes incomplete at stop", f"{self.episodes_incomplete}"),
            ("worker failures / of those hung", f"{self.crashes} / {self.hangs}"),
            ("episodes resumed", f"{self.resumes}"),
            ("steps redone after resume", f"{self.steps_redone}"),
            ("restart latency mean / max (ms)", _pair_ms(d["restart_latency"])),
        ]
        width = max(len(k) for k, _ in rows)
        return "\n".join(f"{k:<{width}}  {v}" for k, v in rows)


def _trip(s: dict[str, float]) -> str:
    return f"{s['mean']:.1f} / {s['p50']:.0f} / {s['p95']:.0f}"


def _trip_ms(s: dict[str, float]) -> str:
    return f"{s['mean'] * 1000:.2f} / {s['p95'] * 1000:.2f} / {s['max'] * 1000:.2f}"


def _pair_ms(s: dict[str, float]) -> str:
    if s["count"] == 0:
        return "-"
    return f"{s['mean'] * 1000:.1f} / {s['max'] * 1000:.1f}"
