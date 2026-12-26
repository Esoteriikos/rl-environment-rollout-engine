"""Command line entry point: ``rollout run`` and ``rollout bench``."""

from __future__ import annotations

import argparse
import sys

from rollout import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rollout",
        description="Collect environment steps through a subprocess pool with async batching.",
    )
    parser.add_argument("--version", action="version", version=f"rollout {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="collect steps and write a replay directory")
    run.add_argument("--env", default="CartPole-v1", help="Gymnasium environment id")
    run.add_argument("--num-envs", type=int, default=8)
    run.add_argument("--steps", type=int, default=20_000, help="environment steps to collect")
    run.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        print(f"rollout run: env={args.env} num_envs={args.num_envs} steps={args.steps}")
        print("Nothing runs yet; the collector lands in the next commits.")
        return 0
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
