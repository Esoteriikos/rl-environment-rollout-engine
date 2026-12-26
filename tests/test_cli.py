from doubles import LinearPolicy
from rollout import cli
from rollout.replay import ReplayReader


def test_run_adds_no_delay_or_crash_unless_asked() -> None:
    args = cli.build_parser().parse_args(["run"])
    assert (args.delay_mean, args.crash_prob, args.device) == (0.0, 0.0, "cuda")


def test_run_writes_a_replay_and_metrics(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "make_policy", lambda args, obs, act: LinearPolicy(4, 2))
    out = tmp_path / "replay"
    assert cli.main(["run", "--num-envs", "2", "--steps", "300", "--out", str(out)]) == 0
    assert "policy utilisation" in capsys.readouterr().out
    assert (out / "metrics.json").exists()
    assert sum(len(e["step"]) for e in ReplayReader(out).episodes()) >= 300
