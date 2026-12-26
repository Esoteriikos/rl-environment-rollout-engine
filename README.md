# rl-environment-rollout-engine

A Python library and command line tool that runs Gymnasium environments in parallel processes and keeps a PyTorch policy on a CUDA GPU supplied with batches. It answers one question: how many environment steps per second can one machine deliver to a learner when environments are slow and uneven, and does the learner ever wait?

- **Batches from whichever environments are ready.** An adaptive rule learns how long each environment takes and what a policy batch costs, and decides when to stop waiting.
- **Continues episodes through crashes and hangs.** Another process picks up from the last checkpoint, and no step is written twice or skipped.
- **Checks its own data.** `rollout verify` reads a replay from disk and looks for repeated steps, gaps and index rows that disagree with the data. It also works on a replay whose collector was killed.
- **Takes your own PyTorch module and Gymnasium environment**, with `Box` or discrete observations and actions, passed between processes in shared memory.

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

Check a replay for repeated steps, gaps and damaged index rows:

```bash
uv run --extra cuda rollout verify runs/mine
```

Tests: `uv run --extra cuda pytest`.

## Results

**Steps per second against `AsyncVectorEnv`.** 16 CartPole-v1 environments with 5 ms of added delay per step on average, and a stand-in policy that takes a set time per batch. Skew is the ratio between the slowest and the fastest environment's delay. Each number is the median of three runs of 5 seconds.

| Policy time per batch | Skew | `AsyncVectorEnv` | Fixed rule (8 ready or 5 ms) | Adaptive rule | Adaptive against `AsyncVectorEnv` |
|---|---|---|---|---|---|
| 1 ms | 1 | 1,233 | 1,844 | 2,201 | 1.79x |
| 1 ms | 4 | 1,034 | 2,004 | 2,382 | 2.30x |
| 1 ms | 16 | 786 | 2,513 | 2,828 | 3.60x |
| 4 ms | 1 | 998 | 1,303 | 1,355 | 1.36x |
| 4 ms | 4 | 861 | 1,316 | 1,382 | 1.60x |
| 4 ms | 16 | 694 | 1,381 | 1,428 | 2.06x |
| 10 ms | 1 | 733 | 732 | 778 | 1.06x |
| 10 ms | 4 | 659 | 722 | 776 | 1.18x |
| 10 ms | 16 | 553 | 706 | 831 | 1.50x |

```bash
uv sync --group dev
uv run python benchmarks/measure.py rule --seed 0 --out results/rule-0.csv
```

**Recovery over long runs.** 16 environments, skew 16, two environments per worker, 20 minutes each. `rollout verify` then read every row back from disk.

| Run | Steps collected | Worker crashes | Hung workers replaced | Episodes resumed | Repeated or missing steps |
|---|---|---|---|---|---|
| More than four crashes per second | 2,536,087 | 5,310 | 0 | 10,620 | 0 |
| Occasional crashes and hangs | 2,712,539 | 274 | 57 | 662 | 0 |

```bash
uv run python benchmarks/measure.py soak --scenario crash-storm --minutes 20 --out results/soak-crash-storm.json
```

**Hung environments.** With 8 environments and a 0.2% chance per step of never returning, `--step-timeout 0.1` delivered 1,096 steps/s over a 15 second run, against 218 without a time limit (`measure.py timeout`).

**Fast environments.** 16 CartPole-v1 environments with no added delay delivered 15,678 steps/s with `--envs-per-worker 4 --checkpoint-every 16`, against 13,804 from `AsyncVectorEnv`, with a stand-in policy that takes a fixed 0.2 ms per batch (`measure.py fast`).

**Many environments on a small machine.** 256 environments with 20 ms of average delay ran in 256 processes on 4 threads and delivered 6,955 steps/s (`measure.py limits`). For fast environments, 16 per process brought 32 environments from 716 MB of worker memory to 84 MB and from 7,523 to 10,086 steps/s (`measure.py workers`).

Hardware for all of the above: GitHub-hosted `ubuntu-latest` runners, 4 threads, AMD EPYC or Intel Xeon. Python 3.13, Gymnasium 1.2.2. Delays, crashes and hangs are injected by `rollout.faults`. The processor and commit are on every row in [`results/`](results/), and [the write-up](docs/writeup.md) has the full tables, with every setting that was measured.

## Design

**The hard problem** has two halves. A GPU policy wants large batches, but environments finish at different times, so waiting for all of them ties every step to the slowest one. And when an environment process dies in the middle of an episode, the recorded data must not repeat a step or hide a gap.

**Batching.** The adaptive rule measures how long each environment takes to step and what a policy batch costs. When some environments are ready, it predicts when the others will finish and compares two choices: run now, and let later finishers wait for the batch to end, or hold until the next few arrive, and let the ready ones wait. It takes whichever makes environments wait less in total, and never holds for longer than one batch takes. A fixed rule, with a minimum batch and a maximum wait, is available through `--min-batch` and `--max-wait`.

**Recovery.** After every `checkpoint_every` steps a worker sends a pickled copy of its environment, random generator included. If the process dies, another one continues from that copy. Steps newer than the last checkpoint stay in memory until a checkpoint covers them, so a crash discards only steps that will be done again. A step that passes `--step-timeout` has its process ended and follows the same path. Set it above the slowest step that a working environment takes. An environment that cannot be pickled starts its next episode instead, and the partial one is indexed with `end_reason` `crash` or `hang`.

**Not stopping for a crash.** Starting a Python process with its imports takes seconds. A background thread does it, spare processes wait already warm, and the collector never waits for a process to start or exit.

**Data layout.** Observations and actions cross processes in shared memory. Trajectories go to fixed-shape NumPy chunks, one file per field, with one line per episode in `episodes.jsonl`.

**Rejected:**

- Writing steps at once and deleting them after a crash. Holding them back keeps files append-only.
- Starting a replacement process at the moment of a crash. The collector would stop while it starts.
- Copying observations through pipes. Large observations would be serialised twice per step.

## Licence

MIT, see [LICENSE](LICENSE).
