import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from rollout.cli import main
from rollout.replay import ReplayReader, ReplayWriter, Transition
from rollout.verify import verify_replay


def write(path, *, episodes=3, length=5, close=True) -> ReplayWriter:
    w = ReplayWriter(path, (1,), np.float32, (), np.int64, chunk_steps=4)
    for e in range(episodes):
        first = w.rows
        for i in range(length):
            obs = np.array([100 * e + i], np.float32)
            last = i == length - 1
            w.append(Transition(obs, obs + 1, np.array(0), 1.0, last, False, 0, e, i), e)
        w.end_episode(
            episode_id=e,
            env_id=0,
            episode_index=e,
            first_row=first,
            length=length,
            episode_return=float(length),
            end_reason="terminated",
        )
    if close:
        w.close()
    return w


def change(path, chunk: int, name: str, row: int, value) -> None:
    arr = np.load(path / "chunks" / f"{chunk:06d}" / f"{name}.npy", mmap_mode="r+")
    arr[row] = value
    arr.flush()


def rewrite_index(path, edit) -> None:
    f = path / "episodes.jsonl"
    rows = [json.loads(line) for line in f.read_text().splitlines()]
    f.write_text("".join(json.dumps(r) + "\n" for r in edit(rows)))


def test_a_good_replay_passes(tmp_path) -> None:
    write(tmp_path / "r")
    report = verify_replay(tmp_path / "r")
    assert report.ok, report
    assert (report.rows, report.episodes, report.closed) == (15, 3, True)
    assert main(["verify", str(tmp_path / "r")]) == 0


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda p: change(p, 0, "step", 1, 0), "stored twice"),
        (lambda p: change(p, 1, "step", 0, 9), "missing before"),
        (lambda p: change(p, 0, "obs", 2, 7.0), "obs differs"),
        (lambda p: change(p, 0, "terminated", 2, True), "after the episode ended"),
        (lambda p: change(p, 0, "episode_id", 2, 8), "two ids"),
        (lambda p: change(p, 0, "reward", 0, 5.0), "return"),
        (lambda p: change(p, 1, "terminated", 0, False), "ends as None"),
        (lambda p: rewrite_index(p, lambda rows: rows[:1] + rows[2:]), "no index row"),
        (lambda p: rewrite_index(p, lambda rows: [*rows, rows[0]]), "indexed twice"),
        (
            lambda p: rewrite_index(
                p, lambda rows: [*rows, rows[0] | {"episode_index": 5, "length": 0}]
            ),
            "jumps to episode 5",
        ),
    ],
)
def test_damage_is_reported(tmp_path, damage, message) -> None:
    write(tmp_path / "r")
    damage(tmp_path / "r")
    report = verify_replay(tmp_path / "r")
    assert any(message in p for p in report.problems), report
    assert main(["verify", str(tmp_path / "r")]) == 1


COLLECT_FOR_EVER = """
import sys
from functools import partial
sys.path.insert(0, sys.argv[2])
from doubles import LinearPolicy, make_counter_env
from rollout.collector import Collector
from rollout.pool import EnvPool, space_shape_dtype
from rollout.replay import ReplayWriter

if __name__ == "__main__":
    with EnvPool(partial(make_counter_env, length=30), 3, checkpoint_every=4) as pool:
        obs = space_shape_dtype(pool.observation_space)
        writer = ReplayWriter(sys.argv[1], *obs, (), "int64", chunk_steps=500)
        Collector(pool, LinearPolicy(3, 2), writer, total_steps=10**9).run()
"""


def test_a_replay_can_be_read_after_its_collector_is_killed(tmp_path) -> None:
    script = tmp_path / "collect.py"
    script.write_text(COLLECT_FOR_EVER)
    out = tmp_path / "r"
    process = subprocess.Popen([sys.executable, str(script), str(out), str(Path(__file__).parent)])
    try:
        deadline = time.monotonic() + 60
        while not (out / "chunks" / "000002").exists():
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
    finally:
        process.kill()
        process.wait()
    assert not (out / "meta.json").exists()
    report = verify_replay(out)
    assert report.ok, report
    assert not report.closed
    assert report.rows >= 1000
    assert report.rows == sum(len(e["step"]) for e in ReplayReader(out).episodes())
