# GPU runbook

Commands that need a CUDA machine, in order. Each entry says what it needs, how long it should take, and which README row it fills.

**Hardware:** one NVIDIA GPU with a CUDA 12.6 or newer driver, 8 or more CPU threads, 16 GB of memory. The networks are small, so any recent GPU will do. Linux is preferred.

**Run times are estimates** worked out from the collection time each command asks for.

## 1. Install

```bash
git clone https://github.com/Esoteriikos/rl-environment-rollout-engine
cd rl-environment-rollout-engine
uv sync --extra cuda --extra rllib
nvidia-smi
```

About 5 minutes, mostly downloads.

## 2. GPU tests (level 1)

```bash
uv run --extra cuda --extra rllib pytest -m gpu
```

Under 1 minute. All selected tests must pass and none may be skipped. Fills no row.

## 3. Quickstart (level 1)

```bash
uv run --extra cuda --extra rllib rollout run --env CartPole-v1 --num-envs 8 --steps 20000 --out runs/quickstart
```

Under 1 minute. Prints the metrics table. Level 1 is met when this and step 2 succeed.

## 4. Comparison on uneven environments (level 2)

```bash
uv run --extra cuda --extra rllib rollout compare --num-envs 16 --skews 1 2 4 8 16 --delay-mean 5 --seconds 20 --repeats 3 --rllib
```

About 25 minutes. Writes `results/compare.csv`. Fills the README rows for skew 1, 2, 4, 8 and 16 with the median of the three repeats.

## 5. Comparison on fast, even environments (level 2)

```bash
uv run --extra cuda --extra rllib rollout compare --num-envs 16 --skews 1 --delay-mean 0 --seconds 20 --repeats 3 --rllib --out results/compare-fast.csv
```

About 5 minutes. Fills the README row "1, no added delay".

## 6. Record

Commit both CSV files, fill the README rows, and raise the level in `PLAN.md` under `## Status`.
