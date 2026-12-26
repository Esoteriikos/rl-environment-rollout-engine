"""Turn the CSV and JSON files in ``results/`` into the tables of the write-up.

    uv run python benchmarks/summarise.py

Each cell is the median over the seeds, with the lowest and highest in brackets where
the spread matters.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load(what: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(RESULTS.glob(f"{what}-[0-9].csv")):
        with open(path, encoding="utf-8") as f:
            rows += csv.DictReader(f)
    return rows


def groups(rows: list[dict[str, str]], keys: Sequence[str]) -> dict[tuple[str, ...], list[dict]]:
    out: dict[tuple[str, ...], list[dict]] = {}
    for row in rows:
        out.setdefault(tuple(row[k] for k in keys), []).append(row)
    return out


def mid(rows: list[dict], name: str) -> float:
    return median(float(r[name]) for r in rows)


def spread(rows: list[dict], name: str) -> str:
    values = [float(r[name]) for r in rows]
    return f"{median(values):,.0f} ({min(values):,.0f} to {max(values):,.0f})"


def table(head: Sequence[str], body: list[Sequence[object]]) -> None:
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for row in body:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def rule() -> None:
    print("### Batching rule, steps per second\n")
    cells = groups(load("rule"), ["batch_ms", "skew", "rule"])
    names = list(dict.fromkeys(k[2] for k in cells))
    body = []
    for batch, skew in dict.fromkeys(k[:2] for k in cells):
        row = [f"{float(batch):g} ms", f"{float(skew):g}"]
        row += [spread(cells[batch, skew, n], "steps_per_second") for n in names]
        body.append(row)
    table(["Batch cost", "Skew", *names], body)


def fast() -> None:
    print("### No added delay, steps per second\n")
    keys = ["collector", "envs_per_worker", "checkpoint_every"]
    cells = groups(load("fast"), ["batch_ms", *keys])
    batches = list(dict.fromkeys(k[0] for k in cells))
    body = [
        [*key, *(spread(cells[b, *key], "steps_per_second") for b in batches)]
        for key in dict.fromkeys(k[1:] for k in cells)
    ]
    head = ["Collector", "Per worker", "Checkpoint every"]
    table([*head, *(f"Batch cost {float(b):g} ms" for b in batches)], body)


def workers() -> None:
    print("### Environments per worker\n")
    body = [
        [
            f"{float(delay):g} ms",
            each,
            rows[0]["processes"],
            spread(rows, "steps_per_second"),
            f"{mid(rows, 'workers_memory_mb'):,.0f} MB",
        ]
        for (delay, each), rows in groups(load("workers"), ["delay_ms", "envs_per_worker"]).items()
    ]
    table(["Added delay", "Per worker", "Processes", "Steps/s", "Worker memory"], body)


def timeout() -> None:
    print("### Step time limit\n")
    body = [
        [limit, spread(rows, "steps_per_second"), f"{mid(rows, 'hangs_ended'):.0f}"]
        for (limit,), rows in groups(load("timeout"), ["step_timeout_s"]).items()
    ]
    table(["Limit, s", "Steps/s", "Hangs ended"], body)


def checkpoint() -> None:
    print("### Checkpoint interval\n")
    body = [
        [
            every,
            crash,
            spread(rows, "steps_per_second"),
            f"{mid(rows, 'crashes'):.0f}",
            f"{mid(rows, 'steps_redone'):.0f}",
        ]
        for (every, crash), rows in groups(
            load("checkpoint"), ["checkpoint_every", "crash_prob"]
        ).items()
    ]
    table(["Every", "Crash probability", "Steps/s", "Crashes", "Steps redone"], body)


def limits() -> None:
    print("### Size\n")
    body = [
        [
            n,
            each,
            f"{mid(rows, 'startup_s'):.1f} s",
            f"{mid(rows, 'collector_descriptors'):.0f}",
            f"{mid(rows, 'workers_memory_mb') / 1024:.1f} GB",
            spread(rows, "steps_per_second"),
        ]
        for (n, each), rows in groups(load("limits"), ["num_envs", "envs_per_worker"]).items()
    ]
    table(
        ["Environments", "Per worker", "Start-up", "Descriptors", "Worker memory", "Steps/s"], body
    )


def soak() -> None:
    print("### Long runs\n")
    body = []
    for path in sorted(RESULTS.glob("soak-*.json")):
        if not path.with_suffix(".csv").exists():
            continue  # written by `rollout run`, which does not sample memory
        r = json.loads(path.read_text(encoding="utf-8"))
        with open(path.with_suffix(".csv"), encoding="utf-8") as f:
            samples = list(csv.DictReader(f))
        # Compare after start-up, when every worker is in place.
        early, late = samples[min(6, len(samples) - 1)], samples[-1]
        body.append(
            [
                r["scenario"],
                f"{r['wall_time'] / 60:.0f} min",
                f"{r['env_steps']:,}",
                f"{r['crashes'] - r['hangs']:,}",
                f"{r['hangs']:,}",
                f"{r['resumes']:,}",
                f"{r['episodes_lost']:,}",
                f"{r['learner_wait']['p99'] * 1000:.1f} / {r['learner_wait']['max'] * 1000:.0f} ms",
                f"{early['collector_memory_mb']} to {late['collector_memory_mb']} MB",
                f"{early['descriptors']} to {late['descriptors']}",
                len(r["replay_problems"]),
            ]
        )
    head = ["Run", "Length", "Steps", "Crashes", "Hangs", "Episodes resumed", "Episodes lost"]
    head += ["Policy wait p99 / max", "Collector memory", "Descriptors", "Replay problems"]
    table(head, body)


def main() -> None:
    rows = load("rule") + load("fast") + load("workers") + load("limits")
    for cpu, count in sorted({(r["cpu"], r["cpu_count"]) for r in rows}):
        print(f"- {cpu}, {count} threads")
    print("- commits:", ", ".join(sorted({r["commit"] for r in rows})), "\n")
    for part in (rule, fast, workers, timeout, checkpoint, limits, soak):
        part()


if __name__ == "__main__":
    main()
