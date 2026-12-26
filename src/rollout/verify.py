"""Check that a replay on disk is what the collector promises: no step twice, no gap
that is not recorded, and an index that agrees with the rows."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rollout.replay import ReplayReader


@dataclass
class Report:
    rows: int = 0
    episodes: int = 0
    closed: bool = False
    unindexed: int = 0
    end_reasons: Counter[str] = field(default_factory=Counter)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def __str__(self) -> str:
        reasons = ", ".join(f"{n} {reason}" for reason, n in self.end_reasons.most_common())
        lines = [f"{self.rows} rows, {self.episodes} episodes ({reasons or 'none indexed'})"]
        if not self.closed:
            lines.append(
                f"the collector stopped without closing this replay; "
                f"{self.unindexed} episodes in progress have no index row"
            )
        lines += [f"PROBLEM: {p}" for p in self.problems]
        lines.append("consistent" if self.ok else f"{len(self.problems)} problems")
        return "\n".join(lines)


def _first(mask: np.ndarray, keys: np.ndarray) -> str:
    env, episode, step = keys[int(np.argmax(mask))].tolist()
    return f"{int(mask.sum())} times, first at env {env} episode {episode} step {step}"


def verify_replay(path: str | Path) -> Report:
    """Read a whole replay and list everything that is wrong with it."""
    reader = ReplayReader(path)
    report = Report(closed=reader.closed)
    problems = report.problems
    data = reader.transitions()
    index = reader.episode_rows()
    report.rows = n = len(data["step"])
    report.end_reasons.update(r["end_reason"] for r in index)

    order = np.lexsort((data["step"], data["episode_index"], data["env_id"]))
    d = {name: arr[order] for name, arr in data.items()}
    keys = np.stack([d["env_id"], d["episode_index"], d["step"]], axis=1).astype(np.int64)
    same = np.zeros(n, dtype=bool)  # same episode as the row before
    if n:
        same[1:] = (keys[1:, :2] == keys[:-1, :2]).all(axis=1)
    starts = np.flatnonzero(~same)
    previous = np.maximum(np.arange(n) - 1, 0)

    repeated = same & (keys[:, 2] == keys[previous, 2])
    if repeated.any():
        problems.append(f"step stored twice {_first(repeated, keys)}")
    gap = np.where(same, keys[:, 2] != keys[previous, 2] + 1, keys[:, 2] != 0) & ~repeated
    if gap.any():
        problems.append(f"step missing before a stored one {_first(gap, keys)}")
    split = same & (d["episode_id"] != d["episode_id"][previous])
    if split.any():
        problems.append(f"episode stored under two ids {_first(split, keys)}")
    done = d["terminated"] | d["truncated"]
    after_end = same & done[previous]
    if after_end.any():
        problems.append(f"step stored after the episode ended {_first(after_end, keys)}")
    axes = tuple(range(1, d["obs"].ndim))
    a, b = d["obs"], d["next_obs"][previous]
    equal = (a == b) | ((a != a) & (b != b))  # NaN observations match themselves
    broken = same & ~equal.all(axis=axes) & ~repeated & ~gap
    if broken.any():
        problems.append(f"obs differs from the next_obs before it {_first(broken, keys)}")

    ends = np.append(starts[1:], n)
    stored = {}
    for lo, hi in zip(starts.tolist(), ends.tolist(), strict=True):
        stored[tuple(keys[lo, :2].tolist())] = (lo, hi)
    indexed: dict[tuple[int, int], dict] = {}
    for row in index:
        key = (row["env_id"], row["episode_index"])
        name = f"env {key[0]} episode {key[1]}"
        if key in indexed:
            problems.append(f"{name} is indexed twice")
        indexed[key] = row
        lo, hi = stored.get(key, (0, 0))
        if row["length"] != hi - lo:
            problems.append(f"{name} has {hi - lo} rows, its index row says {row['length']}")
            continue
        if hi == lo:
            continue
        if row["episode_id"] != d["episode_id"][lo] or row["first_row"] != order[lo]:
            problems.append(f"{name} points at the wrong rows")
        total = float(d["reward"][lo:hi].sum(dtype=np.float64))
        if not np.isclose(row["return"], total, rtol=1e-4, atol=1e-4, equal_nan=True):
            problems.append(f"{name} has return {total}, its index row says {row['return']}")
        ended = (
            "terminated"
            if d["terminated"][hi - 1]
            else "truncated"
            if d["truncated"][hi - 1]
            else None
        )
        cut_short = row["end_reason"] in ("crash", "hang", "incomplete")
        if ended != (None if cut_short else row["end_reason"]):
            problems.append(f"{name} ends as {ended}, its index row says {row['end_reason']}")

    everything = stored.keys() | indexed.keys()
    report.episodes = len(everything)
    last: dict[int, int] = {}
    for env, episode in sorted(everything):
        if episode != last.get(env, -1) + 1:
            problems.append(f"env {env} jumps to episode {episode} without a record in between")
        last[env] = episode
    unindexed = stored.keys() - indexed.keys()
    report.unindexed = len(unindexed)
    for env, episode in sorted(unindexed):
        # A collector that was killed leaves at most the newest episode of each environment.
        if reader.closed or episode != last[env]:
            problems.append(f"env {env} episode {episode} has no index row")
    return report
