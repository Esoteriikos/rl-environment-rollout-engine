import csv
import sys
from functools import partial

import pytest

from doubles import LinearPolicy, make_counter_env
from rollout.compare import MODES, compare, run_async_vector_env, run_engine, run_rllib, write_csv
from rollout.faults import FaultConfig
from rollout.rule import FixedRule

make_env = partial(make_counter_env, length=20)


def test_compare_writes_one_row_per_mode(tmp_path) -> None:
    rows = list(
        compare(
            make_env,
            2,
            LinearPolicy(3, 2),
            skews=[4.0],
            delay_mean=0.01,
            delay_jitter=0.0,
            seconds=1.0,
            min_batch=1,
            max_wait=0.0,
        )
    )
    write_csv(tmp_path / "out" / "c.csv", rows)
    with open(tmp_path / "out" / "c.csv", encoding="utf-8") as f:
        read = list(csv.DictReader(f))
    assert [r["mode"] for r in read] == list(MODES)
    assert all(int(r["env_steps"]) > 0 for r in read)
    assert [float(r["mean_batch"]) for r in read[:2]] == [2.0, 2.0]


def test_a_dead_worker_ends_the_baseline_but_not_the_engine() -> None:
    fault = FaultConfig(crash_at_steps=(5,), crash_slots=(1,), delay_mean=0.01)
    with pytest.raises((EOFError, OSError)):
        run_async_vector_env(make_env, 2, LinearPolicy(3, 2), fault=fault, seconds=5.0)
    m = run_engine(
        make_env, 2, LinearPolicy(3, 2), fault=fault, seconds=1.0, rule=FixedRule(2, None)
    )
    assert m.crashes == 1
    assert m.env_steps > 12


@pytest.mark.skipif(sys.platform == "win32", reason="checked on Linux")
def test_rllib_samples_the_same_environments() -> None:
    pytest.importorskip("ray.rllib")
    fault = FaultConfig(delay_mean=0.005, delay_skew=2.0)
    m = run_rllib(make_env, 2, fault=fault, seconds=1.0, hidden=16, layers=1, num_gpus=0)
    # 1.33 times the mean delay is the slower environment's step, so 300 steps/s is the cap.
    assert 20 < m.steps_per_second < 300
    assert m.episodes_completed > 0
