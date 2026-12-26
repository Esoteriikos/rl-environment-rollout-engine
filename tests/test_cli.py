from rollout.cli import build_parser


def test_run_parser_defaults() -> None:
    args = build_parser().parse_args(["run"])
    assert args.env == "CartPole-v1"
    assert args.num_envs == 8
