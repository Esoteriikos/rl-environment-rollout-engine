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


def test_compare_writes_results_with_the_machine_columns(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cli, "make_policy", lambda args, obs, act: LinearPolicy(4, 2))
    monkeypatch.setattr(cli, "describe_machine", lambda device: {"gpu": device})
    out = tmp_path / "compare.csv"
    argv = ["compare", "--num-envs", "2", "--skews", "2", "--seconds", "0.5", "--repeats", "1"]
    assert cli.main([*argv, "--out", str(out)]) == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    assert lines[0].endswith("gpu")


def test_the_rule_is_adaptive_unless_a_fixed_one_is_asked_for() -> None:
    def rule(*argv: str) -> str:
        return str(cli.make_rule(cli.build_parser().parse_args(["run", *argv])))

    assert rule().startswith("adaptive")
    assert rule("--min-batch", "3") == "fixed, min batch 3, max wait 5 ms"
    assert rule("--max-wait", "-1") == "fixed, min batch 4, max wait no limit"
