"""What a learner cares about: steps per second, whether the policy was busy, how long
it waited, and how many episodes were lost."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    a = np.asarray(values, dtype=np.float64)
    return {
        "count": int(a.size),
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
    }


@dataclass
class Metrics:
    num_envs: int = 0
    min_batch: int = 0
    max_wait: float | None = None
    startup_time: float = 0.0
    wall_time: float = 0.0
    env_steps: int = 0
    steps_redone: int = 0
    policy_busy_time: float = 0.0
    learner_wait_time: float = 0.0
    batches: int = 0
    batch_sizes: list[int] = field(default_factory=list, repr=False)
    waits: list[float] = field(default_factory=list, repr=False)
    env_step_times: list[float] = field(default_factory=list, repr=False)
    episodes_completed: int = 0
    episodes_lost: int = 0
    episodes_incomplete: int = 0
    crashes: int = 0
    hangs: int = 0
    resumes: int = 0
    restart_latencies: list[float] = field(default_factory=list, repr=False)

    @property
    def steps_per_second(self) -> float:
        return self.env_steps / self.wall_time if self.wall_time > 0 else 0.0

    @property
    def policy_utilisation(self) -> float:
        return self.policy_busy_time / self.wall_time if self.wall_time > 0 else 0.0

    @property
    def mean_batch_size(self) -> float:
        return float(np.mean(self.batch_sizes)) if self.batch_sizes else 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("batch_sizes", "waits", "env_step_times", "restart_latencies"):
            d.pop(k)
        d.update(
            steps_per_second=self.steps_per_second,
            policy_utilisation=self.policy_utilisation,
            batch_size=_summary([float(b) for b in self.batch_sizes]),
            learner_wait=_summary(self.waits),
            env_step_time=_summary(self.env_step_times),
            restart_latency=_summary(self.restart_latencies),
        )
        return d

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def table(self) -> str:
        d = self.to_dict()
        rows = [
            ("environments", f"{self.num_envs}"),
            ("batch rule", f"min_batch={self.min_batch} max_wait={_fmt_wait(self.max_wait)}"),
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


def _fmt_wait(w: float | None) -> str:
    return "inf" if w is None else f"{w * 1000:.1f}ms"


def _trip(s: dict[str, float]) -> str:
    return f"{s['mean']:.1f} / {s['p50']:.0f} / {s['p95']:.0f}"


def _trip_ms(s: dict[str, float]) -> str:
    return f"{s['mean'] * 1000:.2f} / {s['p95'] * 1000:.2f} / {s['max'] * 1000:.2f}"


def _pair_ms(s: dict[str, float]) -> str:
    if s["count"] == 0:
        return "-"
    return f"{s['mean'] * 1000:.1f} / {s['max'] * 1000:.1f}"
