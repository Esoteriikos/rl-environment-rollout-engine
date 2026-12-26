import numpy as np
import pytest

from rollout.metrics import Histogram, Metrics


def test_histogram_matches_numpy_on_a_skewed_sample() -> None:
    values = np.random.default_rng(0).lognormal(-6, 1.5, size=20_000)
    h = Histogram()
    for v in values:
        h.add(float(v))
    s = h.summary()
    assert s["mean"] == pytest.approx(values.mean())
    assert s["max"] == values.max()
    for q in (50, 95, 99):
        assert s[f"p{q}"] == pytest.approx(np.percentile(values, q), rel=0.03)
    assert len(h._buckets) < 1000


def test_histogram_takes_zero_and_nothing() -> None:
    h = Histogram()
    assert h.summary()["p95"] == 0.0
    h.add(0.0)
    h.add(2.0)
    assert (h.percentile(50), h.percentile(99)) == (0.0, 2.0)


def test_metrics_serialise(tmp_path) -> None:
    m = Metrics(num_envs=2, wall_time=2.0, env_steps=10, policy_busy_time=0.5)
    m.batch_sizes.add(4)
    m.save(tmp_path / "m.json")
    assert '"steps_per_second": 5.0' in (tmp_path / "m.json").read_text()
    assert "25.0 %" in m.table()
