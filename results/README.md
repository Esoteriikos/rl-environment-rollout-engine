# Results

Raw output, one file per run. Every row names the processor, the library versions and the commit.

| Files | Command | What it varies |
|---|---|---|
| `rule-*.csv` | `benchmarks/measure.py rule` | Batching rule, policy cost and skew, with `AsyncVectorEnv` as the baseline |
| `fast-*.csv` | `benchmarks/measure.py fast` | The same baseline on environments with no added delay |
| `workers-*.csv` | `benchmarks/measure.py workers` | Environments per process |
| `timeout-*.csv` | `benchmarks/measure.py timeout` | Step time limit when some steps never return |
| `checkpoint-*.csv` | `benchmarks/measure.py checkpoint` | Steps between checkpoints, with and without crashes |
| `limits-*.csv` | `benchmarks/measure.py limits` | Number of environments |
| `soak-*.json`, `soak-*.csv` | `benchmarks/measure.py soak` | 20 minute runs with crashes and hangs. The CSV has memory and descriptors every 10 seconds |

The number in a file name is the seed. The `measure` workflow in GitHub Actions runs all of `benchmarks/measure.py`, and `benchmarks/summarise.py` prints the tables in [`docs/writeup.md`](../docs/writeup.md).

**Data source.** The environments are Gymnasium's CartPole-v1. Delays, crashes and hangs are injected by `rollout.faults`. The policy in `benchmarks/measure.py` is a stand-in that takes a set time per batch.
