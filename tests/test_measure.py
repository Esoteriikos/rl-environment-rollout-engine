"""The measurement script and the open file limit, on Linux where both apply."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="uses /proc and ulimit")
ROOT = Path(__file__).parents[1]


def measure(*argv: str) -> None:
    subprocess.run([sys.executable, str(ROOT / "benchmarks/measure.py"), *argv], check=True)


def test_a_table_has_the_machine_in_every_row(tmp_path) -> None:
    out = tmp_path / "timeout.csv"
    measure("timeout", "--seconds", "0.3", "--out", str(out))
    with open(out, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["step_timeout_s"] for r in rows] == ["none", "2.0", "0.5", "0.1"]
    assert all(r["cpu"] and int(float(r["steps_per_second"])) > 0 for r in rows)


@pytest.mark.parametrize("scenario", ["resume", "restart-with-loss"])
def test_a_short_soak_passes_its_own_check(tmp_path, scenario) -> None:
    out = tmp_path / "soak.json"
    measure("soak", "--scenario", scenario, "--minutes", "0.2", "--out", str(out))
    result = json.loads(out.read_text())
    assert result["replay_problems"] == []
    assert result["replay_rows"] == result["env_steps"] > 1000
    assert out.with_suffix(".csv").exists()


TOO_MANY = """
import resource, sys
from functools import partial
sys.path.insert(0, sys.argv[1])
from doubles import make_counter_env
from rollout.pool import EnvPool

if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_NOFILE, (40, 40))
    with EnvPool(make_counter_env, 40) as pool:
        ready = 0
        while ready < 40:
            ready += len(pool.wait(1.0))
"""


def test_running_out_of_file_descriptors_is_an_error_and_not_a_hang(tmp_path) -> None:
    script = tmp_path / "too_many.py"
    script.write_text(TOO_MANY)
    done = subprocess.run(
        [sys.executable, str(script), str(ROOT / "tests")],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 1
    assert "ulimit -n" in done.stderr, done.stderr
