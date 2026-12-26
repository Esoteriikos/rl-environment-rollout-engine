# GPU runbook

Commands that need a CUDA machine, in order. Each entry says what it needs, how long it should take, and which file it writes.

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

## 2. GPU tests

```bash
uv run --extra cuda --extra rllib pytest -m gpu
```

Under 1 minute. All selected tests must pass and none may be skipped. Writes no file.

## 3. Quickstart

```bash
uv run --extra cuda --extra rllib rollout run --env CartPole-v1 --num-envs 8 --steps 20000 --out runs/quickstart
```

Under 1 minute. Prints the metrics table and writes the replay to `runs/quickstart`. Then check what it wrote:

```bash
uv run --extra cuda --extra rllib rollout verify runs/quickstart
```

It must report no problems.

## 4. Comparison on uneven environments

```bash
uv run --extra cuda --extra rllib rollout compare --num-envs 16 --skews 1 2 4 8 16 --delay-mean 5 --seconds 20 --repeats 3 --rllib
```

About 30 minutes: five ways of collecting, five skews, three repeats, 20 seconds each, plus start-up. Writes `results/compare.csv`.

## 5. Comparison on fast, even environments

```bash
uv run --extra cuda --extra rllib rollout compare --num-envs 16 --skews 1 --delay-mean 0 --seconds 20 --repeats 3 --rllib --out results/compare-fast.csv
```

About 7 minutes. Writes `results/compare-fast.csv`.

## 6. Long run with crashes, hangs and skew

```bash
uv run --extra cuda --extra rllib rollout run --num-envs 16 --envs-per-worker 2 --checkpoint-every 4 --spares 2 --steps 100000000 --seconds 1800 --delay-mean 4 --delay-skew 16 --delay-jitter 1 --crash-prob 0.0001 --hang-prob 0.00002 --step-timeout 1 --out runs/soak --metrics-json results/soak-gpu.json
uv run --extra cuda --extra rllib rollout verify runs/soak
```

About 32 minutes, and up to 1 GB of disk under `runs/`. `rollout verify` must report no problems. Writes `results/soak-gpu.json`.

## 7. Record

Commit the two CSV files and `results/soak-gpu.json`, and add their tables to the README and `docs/writeup.md`, with the median of the three repeats.
