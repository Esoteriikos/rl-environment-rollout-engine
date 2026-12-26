# rl-environment-rollout-engine

A Python library and command line tool that runs Gymnasium environments in parallel processes and keeps a PyTorch policy on a CUDA GPU supplied with batches. It answers one question: how many environment steps per second can one machine deliver to a learner when environments are slow and uneven, and does the learner ever wait?

## Quickstart

You need Python 3.12 or newer, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with a CUDA 12.6 or newer driver.

```bash
git clone https://github.com/Esoteriikos/rl-environment-rollout-engine
cd rl-environment-rollout-engine
uv sync --extra cuda
uv run --extra cuda rollout run --env CartPole-v1 --num-envs 8 --steps 20000
```

This collects 20,000 steps, writes them to `runs/<time>/` and prints a table with steps per second, policy utilisation, learner wait, batch sizes and episodes lost.

To see recovery at work, make the environments slow, uneven and prone to crashing:

```bash
uv run --extra cuda rollout run --num-envs 8 --steps 20000 --delay-mean 2 --delay-skew 8 --crash-prob 0.002
```

From Python, with your own network and environment:

```python
from functools import partial

from rollout.collector import Collector
from rollout.envs import make_gym_env
from rollout.policy import CudaPolicy
from rollout.pool import EnvPool, space_shape_dtype
from rollout.replay import ReplayReader, ReplayWriter

if __name__ == "__main__":
    with EnvPool(partial(make_gym_env, "CartPole-v1"), num_envs=8) as pool:
        policy = CudaPolicy(my_module, pool.observation_space, pool.action_space, max_batch=8)
        writer = ReplayWriter(
            "runs/mine",
            *space_shape_dtype(pool.observation_space),
            *space_shape_dtype(pool.action_space),
        )
        metrics = Collector(pool, policy, writer, total_steps=20_000).run()

    print(metrics.table())
    episodes = ReplayReader("runs/mine").episodes()
```

Tests: `uv run --extra cuda pytest`.

## Results

One command produces every row and writes `results/compare.csv`, with the GPU, library versions and commit on each line:

```bash
uv run --extra cuda rollout compare --env CartPole-v1 --num-envs 16 --skews 1 2 4 8 16 --delay-mean 5 --seconds 20 --repeats 3
```

It takes about 20 minutes. Skew is the ratio between the slowest and the fastest environment's added delay. The average delay is 5 ms at every skew. To produce a single row, pass one value to `--skews`.

Add `--rllib` to measure Ray RLlib's sampler as well, after `uv sync --extra cuda --extra rllib`. RLlib steps the same environments in lockstep and brings its own network of the same width and depth.

Fast, even environments are the case where lockstep stepping should win:

```bash
uv run --extra cuda rollout compare --num-envs 16 --skews 1 --delay-mean 0 --out results/compare-fast.csv
```

| Skew | `AsyncVectorEnv` steps/s | This engine, lockstep, steps/s | This engine steps/s | `AsyncVectorEnv` policy busy | This engine policy busy | Hardware | Commit |
|---|---|---|---|---|---|---|---|
| 1 | | | | | | | |
| 2 | | | | | | | |
| 4 | | | | | | | |
| 8 | | | | | | | |
| 16 | | | | | | | |
| 1, no added delay | | | | | | | |

The lockstep column is this engine told to wait for every environment. Its gap to `AsyncVectorEnv` is the cost of checkpoints and bookkeeping. Its gap to the next column is what the batching rule brings.

## Design

**The hard problem** has two halves. A GPU policy wants large batches, but environments finish at different times, so waiting for all of them ties every step to the slowest one. And when an environment process dies in the middle of an episode, the recorded data must not repeat a step or hide a gap.

**Batching.** The adaptive rule measures how long each environment takes to step and what a policy batch costs. When some environments are ready, it predicts when the others will finish and compares two choices: run now, and let later finishers wait for the batch to end, or hold until the next few arrive, and let the ready ones wait. It takes whichever makes environments wait less in total, and never holds for longer than one batch takes. A fixed rule, with a minimum batch and a maximum wait, is available through `--min-batch` and `--max-wait`.

**Recovery.** After every `checkpoint_every` steps a worker sends a pickled copy of its environment, random generator included. If the process dies, another one continues from that copy. Steps newer than the last checkpoint stay in memory until a checkpoint covers them, so a crash discards only steps that will be done again. An environment that cannot be pickled starts its next episode instead, and the partial one is indexed with `end_reason: "crash"`.

**Not stopping for a crash.** Starting a Python process with its imports takes seconds. A background thread does it, spare processes wait already warm, and the collector never waits for a process to start or exit.

**Data layout.** Observations and actions cross processes in shared memory. Trajectories go to fixed-shape NumPy chunks, one file per field, with one line per episode in `episodes.jsonl`.

**Rejected:**

- Writing steps at once and deleting them after a crash. Holding them back keeps files append-only.
- Several environments per process. One crash would then cost several episodes.
- Copying observations through pipes. Large observations would be serialised twice per step.

## Limits

- When environments are fast and even, lockstep stepping is close to the best possible, and the checkpoints here are extra work. `--checkpoint-every` lowers that cost in exchange for more repeated steps after a crash.
- Batches favour fast environments, so they contribute more steps than slow ones. A learner that needs equal shares has to resample by `env_id`.
- Resuming exactly depends on pickling capturing the whole environment. State held outside the Python object, such as a connection to a simulator server, is not restored.
- An environment that hangs without exiting is not detected. It holds its slot until the run ends.
- If crashes come faster than replacements start, slots stay empty until one is warm. `--spares` sets how many are kept ready.
- Observations must be `Box` or discrete arrays, and `CudaPolicy` handles `Discrete` and `Box` actions. Action log-probabilities are not stored.
- One machine, one policy. There is no multi-node mode.
