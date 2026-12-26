"""Command line entry point: ``rollout run``, ``rollout verify`` and ``rollout compare``."""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import gymnasium as gym

from rollout import __version__
from rollout.collector import Collector
from rollout.envs import make_gym_env
from rollout.faults import FaultConfig
from rollout.pool import EnvPool, space_shape_dtype
from rollout.replay import ReplayWriter
from rollout.rule import AdaptiveRule, BatchRule, FixedRule
from rollout.verify import verify_replay

if TYPE_CHECKING:
    from rollout.policy import Policy


def add_policy_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--device", default="cuda", help="CUDA device, for example cuda:1")
    p.add_argument("--hidden", type=int, default=256, help="policy hidden layer width")
    p.add_argument("--layers", type=int, default=2, help="policy hidden layers")
    p.add_argument("--weights", default=None, help="state_dict file for the policy")
    p.add_argument("--sample", action="store_true", help="sample actions instead of argmax")


def add_compare_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--env", default="CartPole-v1", help="Gymnasium environment id")
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--seed", type=int, default=0, help="seed of the policy weights")
    p.add_argument("--skews", type=float, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--delay-mean", type=float, default=5.0, help="added env delay, ms per step")
    p.add_argument("--delay-jitter", type=float, default=0.5, help="lognormal sigma on delay")
    p.add_argument("--seconds", type=float, default=20.0, help="collection time per row")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--min-batch", type=int, default=None, help="of engine_fixed, default half")
    p.add_argument("--max-wait", type=float, default=5.0, help="of engine_fixed, ms")
    p.add_argument("--checkpoint-every", type=int, default=1)
    p.add_argument("--rllib", action="store_true", help="also measure Ray RLlib's sampler")
    p.add_argument("--out", default="results/compare.csv")
    add_policy_args(p)


def add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--env", default="CartPole-v1", help="Gymnasium environment id")
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--steps", type=int, default=20_000, help="environment steps to collect")
    p.add_argument("--seconds", type=float, default=None, help="stop after this many seconds")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--min-batch", type=int, default=None, help="use a fixed rule: run at this many ready"
    )
    p.add_argument(
        "--max-wait",
        type=float,
        default=None,
        help="use a fixed rule: ms the oldest ready env may wait, -1 for no limit",
    )
    p.add_argument("--checkpoint-every", type=int, default=1)
    p.add_argument("--envs-per-worker", type=int, default=1, help="environments per process")
    p.add_argument(
        "--step-timeout", type=float, default=None, help="seconds before a step counts as hung"
    )
    p.add_argument("--spares", type=int, default=1, help="warm spare worker processes")
    add_policy_args(p)
    p.add_argument("--delay-mean", type=float, default=0.0, help="added env delay, ms per step")
    p.add_argument("--delay-skew", type=float, default=1.0, help="slowest / fastest env delay")
    p.add_argument("--delay-jitter", type=float, default=0.0, help="lognormal sigma on delay")
    p.add_argument("--crash-prob", type=float, default=0.0, help="per-step crash probability")
    p.add_argument("--hang-prob", type=float, default=0.0, help="per-step hang probability")
    p.add_argument("--crash-kind", choices=["hard", "soft"], default="hard")
    p.add_argument("--out", default=None, help="replay directory (default runs/<time>)")
    p.add_argument("--no-replay", action="store_true", help="do not write trajectories")
    p.add_argument("--chunk-steps", type=int, default=4096)
    p.add_argument("--metrics-json", default=None, help="also write metrics here")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rollout",
        description="Collect environment steps through a subprocess pool with async batching.",
    )
    parser.add_argument("--version", action="version", version=f"rollout {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="collect steps and write a replay directory")
    add_run_args(run)
    check = sub.add_parser("verify", help="check a replay directory for gaps and repeats")
    check.add_argument("replay", help="directory written by rollout run")
    comp = sub.add_parser("compare", help="measure against Gymnasium's AsyncVectorEnv")
    add_compare_args(comp)
    return parser


def make_policy(args: argparse.Namespace, obs_space: gym.Space, act_space: gym.Space) -> Policy:
    # Workers re-import this module when it is the entry point; keep PyTorch out of them.
    import torch

    from rollout.policy import MLP, CudaPolicy

    torch.manual_seed(args.seed)
    module = MLP(obs_space, act_space, args.hidden, args.layers)
    if args.weights:
        module.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    return CudaPolicy(
        module,
        obs_space,
        act_space,
        max_batch=args.num_envs,
        device=args.device,
        sample=args.sample,
        seed=args.seed,
    )


def make_rule(args: argparse.Namespace) -> BatchRule:
    if args.min_batch is None and args.max_wait is None:
        return AdaptiveRule()
    max_wait = 5.0 if args.max_wait is None else args.max_wait
    return FixedRule(
        args.min_batch or max(1, args.num_envs // 2), None if max_wait < 0 else max_wait / 1000.0
    )


def run_command(args: argparse.Namespace) -> int:
    fault = None
    if args.delay_mean > 0 or args.crash_prob > 0 or args.hang_prob > 0:
        fault = FaultConfig(
            delay_mean=args.delay_mean / 1000.0,
            delay_skew=args.delay_skew,
            delay_jitter=args.delay_jitter,
            crash_prob=args.crash_prob,
            crash_kind=args.crash_kind,
            hang_prob=args.hang_prob,
        )
    pool = EnvPool(
        partial(make_gym_env, args.env),
        args.num_envs,
        fault=fault,
        seed=args.seed,
        checkpoint_every=args.checkpoint_every,
        envs_per_worker=args.envs_per_worker,
        spares=args.spares,
        step_timeout=args.step_timeout,
    )
    try:
        policy = make_policy(args, pool.observation_space, pool.action_space)
        writer = None
        if not args.no_replay:
            out = Path(args.out) if args.out else Path("runs") / time.strftime("%Y%m%d-%H%M%S")
            writer = ReplayWriter(
                out,
                *space_shape_dtype(pool.observation_space),
                *space_shape_dtype(pool.action_space),
                chunk_steps=args.chunk_steps,
            )
        collector = Collector(
            pool,
            policy,
            writer,
            total_steps=args.steps,
            rule=make_rule(args),
            max_seconds=args.seconds,
        )
        metrics = collector.run()
    finally:
        pool.close()
    print(metrics.table())
    if writer is not None:
        metrics.save(writer.path / "metrics.json")
        print(f"replay: {writer.path} ({writer.rows} rows, {writer.episodes} episodes)")
    if args.metrics_json:
        metrics.save(args.metrics_json)
    return 0


def compare_command(args: argparse.Namespace) -> int:
    from rollout.compare import compare, run_rllib, write_csv

    make_env = partial(make_gym_env, args.env)
    probe = make_env()
    policy = make_policy(args, probe.observation_space, probe.action_space)
    probe.close()
    where = describe_machine(args.device)
    rows = []
    print(f"{'mode':<17} {'skew':>5} {'steps/s':>9} {'policy busy':>12} {'mean batch':>11}")
    for row in compare(
        make_env,
        args.num_envs,
        policy,
        skews=args.skews,
        delay_mean=args.delay_mean / 1000.0,
        delay_jitter=args.delay_jitter,
        seconds=args.seconds,
        min_batch=args.min_batch or max(1, args.num_envs // 2),
        max_wait=args.max_wait / 1000.0,
        checkpoint_every=args.checkpoint_every,
        repeats=args.repeats,
        rllib=partial(run_rllib, hidden=args.hidden, layers=args.layers) if args.rllib else None,
    ):
        rows.append({**row, "env": args.env, "hidden": args.hidden, "layers": args.layers, **where})
        write_csv(args.out, rows)
        busy = row["policy_utilisation"]
        print(
            f"{row['mode']:<17} {row['skew']:>5g} {row['steps_per_second']:>9,.0f} "
            f"{'' if busy == '' else format(busy, '.1%'):>12} {row['mean_batch']:>11.1f}",
            flush=True,
        )
    print(f"wrote {args.out}")
    return 0


def describe_machine(device: str) -> dict[str, str]:
    """The columns that let someone else judge or repeat a row."""
    import torch

    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=False
    )
    return {
        "gpu": torch.cuda.get_device_name(device),
        "cpu_count": str(os.cpu_count()),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gymnasium": gym.__version__,
        "commit": commit.stdout.strip(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return run_command(args)
    if args.command == "verify":
        report = verify_replay(args.replay)
        print(report)
        return 0 if report.ok else 1
    if args.command == "compare":
        return compare_command(args)
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
