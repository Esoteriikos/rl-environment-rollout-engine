# Plan: rl-environment-rollout-engine

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

## Status

- **Level 1, works: code complete, waiting for a run on a CUDA machine.** Workers, batching, recovery, replay, metrics and the CLI pass their tests on Linux and Windows with a test policy. `CudaPolicy` and the quickstart have not been run on a GPU yet. To close: `uv sync --extra cuda`, `uv run --extra cuda pytest -m gpu`, then the README quickstart.
- **Level 2, measured: `rollout compare` is written, no results recorded.** To close: run the README command, commit `results/compare.csv`, fill the table. `--rllib` adds Ray RLlib's sampler. CI runs it on Linux for one second with a small network, only to show that it works.
- Levels 3 and 4: not started.

### `rl-environment-rollout-engine` (backlog)

**Key features:** Parallel environments, async batching, crash recovery

**Question:** how many environment steps per second can one machine deliver to a learner when the environments are slow and uneven, and does the learner ever wait?

**One sentence:** a Python library and CLI that runs Gymnasium environments in a pool of subprocesses with shared-memory observations, forms policy batches from whichever environments are ready instead of waiting for all of them, restarts crashed workers without losing or duplicating trajectory data, and writes fixed-shape trajectory chunks to disk with the metrics a learner cares about.

**Baseline:** Gymnasium's `AsyncVectorEnv`. It steps every environment in lockstep: one `step` call returns when the slowest environment has returned, so with uneven step times the whole batch runs at the speed of the slowest one, and a worker that dies takes the vector environment with it. Level 2 also compares against Ray RLlib's sampler if it installs on this machine.

**Hard problem:** two things pull against each other. A batched policy is most efficient with large batches, but environments finish at different times, so waiting for a full batch leaves the policy idle while waiting for the slowest environment, and firing on every ready environment gives batches of one. The collector has to decide when a batch is big enough and when it has waited long enough. Separately, when an environment process dies mid-episode, the trajectory data already recorded must stay consistent: no duplicated steps if the episode resumes, no gap that looks like a normal episode end if it does not.

**Design, in short:**

- *Workers.* One subprocess per environment (`multiprocessing`, spawn start method so Windows and Linux behave the same). Observations, final observations and actions live in `multiprocessing.shared_memory` arrays indexed by environment slot; only small step records (reward, flags, timings, optional checkpoint) go over a pipe. The collector waits on all worker pipes at once with `multiprocessing.connection.wait`.
- *Async batching.* The collector keeps a ready set. A batch fires when the ready set reaches `min_batch`, or when the oldest ready environment has waited `max_wait`, whichever is first. Anything else that has already arrived is swept into the batch without blocking. Setting `min_batch = num_envs` reproduces lockstep stepping, which is the baseline's behaviour and a useful control.
- *Crash recovery.* The supervisor detects a dead pipe or process and starts a new worker in the same slot. For environments that can be checkpointed (the worker pickles the environment, including its random generator, every `checkpoint_every` steps and sends the bytes with the step record), the replacement restores the checkpoint and continues the episode. Transitions recorded after the last checkpoint are held back from the replay writer until the next checkpoint covers them, so a crash drops only uncommitted steps, which are then re-done; nothing is written twice. With `checkpoint_every = 1` nothing is ever held back. For environments that cannot be checkpointed the episode is restarted from a fresh reset and the partial episode is written to the episode index with `end_reason = "crash"` and counted as lost.
- *Trajectory output.* Fixed-shape chunks of `chunk_steps` transitions, one NumPy `.npy` memmap per field (obs, next_obs, action, reward, terminated, truncated, env_id, episode_id, step), plus `episodes.jsonl` with one row per episode: id, env, first row, length, return, end reason. A reader rebuilds episodes from this.
- *Policies.* One interface: `act(batch_obs) -> batch_actions`. `CudaPolicy` runs any `nn.Module` on a CUDA device, staging observations in one page-locked buffer.
- *Fault injection.* A wrapper that adds per-step delay (fixed or skewed per environment) and crashes (hard: the process exits from inside `step`; soft: `step` raises). Used in tests and in the level 2 measurements. All crashes and delays in this repo are injected; nothing here is a real production failure.
- *Metrics.* Environment steps per second, policy utilisation (fraction of wall time the policy is executing a batch), learner wait time (time the policy spends idle between batches, total and per batch), batch size distribution, episodes completed, episodes lost, crashes, resumes.

| Level | Features |
|---|---|
| 1 Works | `rollout run --env CartPole-v1 --num-envs 8` collects a fixed number of steps through the subprocess pool with async batching, fault injection, crash recovery with checkpoint resume, chunked replay output and a metrics table; tests with deterministic seeds show episodes collected with injected crashes equal episodes collected without them; CI green on Linux and Windows |
| 2 Measured | steps per second and policy utilisation against `AsyncVectorEnv` (and RLlib's sampler if it installs) across environment speed skew and policy compute time, in `results/` and the README, including where this project loses |
| 3 Hard part | an adaptive batching rule that sets `min_batch` and `max_wait` from measured step time distributions and policy cost; more than one environment per worker; a step timeout that kills and restarts a hung environment; tests showing each choice helps against the fixed rule |
| 4 Proven | long runs with high crash rates and skew, replay files verified for consistency afterwards, memory and file descriptor limits stated, write-up |

- **Done when (level 1):** a stranger clones the repo, runs one command and sees a metrics table and a replay directory; the equivalence test passes with injected crashes; `AsyncVectorEnv` is shown dying on the same injected crash that this project survives.
- **Needs:** an NVIDIA GPU for the policy. Gymnasium, NumPy, PyTorch.
- **Risk:** the win over `AsyncVectorEnv` only exists when environments are uneven or the policy is cheap relative to environment steps. With uniform fast environments and an expensive policy, lockstep batching is close to optimal and this project's extra bookkeeping is pure overhead. Level 2 measures both regimes.

## Decisions

- **2026-12-25, one environment per worker process at level 1.** Several environments per worker would cut process count and pipe traffic, but it makes crash recovery coarser (one crash takes several episodes) and complicates the ready set. One per worker keeps the recovery story exact; several per worker is level 3 work.
- **2026-12-25, checkpoint by pickling the whole environment.** Gymnasium has no standard state get/set. Pickling the environment object captures the physics state, the wrappers (including `TimeLimit`'s step counter) and the random generator, so a resumed episode is bit-identical. Environments that fail to pickle fall back to restart-with-loss. Cost is measured in level 2; `checkpoint_every` trades that cost against re-done work.
- **2026-12-25, hold back transitions after the last checkpoint instead of rolling back files.** Writing then deleting rows from memmaps is error-prone. Holding back at most `checkpoint_every - 1` transitions per environment in memory is simple and keeps the on-disk chunks append-only.
- **2026-12-25, `max_wait` measured from the oldest ready environment, not from the last batch.** The bound a learner cares about is how long a finished environment sits idle; measuring from the last batch would let a lone ready environment wait indefinitely while others are slow.
- **2026-12-25, argparse, not click.** The CLI is two subcommands; a dependency is not worth it.
- **2026-12-25, warm spare worker processes.** Starting a worker on this machine takes 4 to 6 seconds (Windows, interpreter start plus importing gymnasium, which alone is 2.5 s), so a restart from scratch would leave a slot idle for that long after every crash. The pool keeps `spares` (default 1) processes started and waiting for a configuration; a dead slot is handed to a spare at once and a new spare is started in the background. Restart latency then equals the time to unpickle the checkpoint or build the environment. Cost: one idle process per spare.
- **2026-12-26, the policy runs on CUDA only.** The deterministic policy used by the crash equivalence tests lives in `tests/doubles.py`. PyTorch is an extra (`cuda`) because the workers and the replay reader do not need it, and the unit tests install a smaller build through the `unit` group.
- **2026-12-26, replacement workers start on a background thread.** Creating a process inside the collector loop took 70 to 460 ms per crash on the development laptop (Windows 11, 14 threads, Python 3.13), and sending a checkpoint to a process still importing could block for seconds. With 8 CartPole environments, 2 ms mean delay, skew 4 and a crash probability of 0.002 per step, the longest gap between policy batches was 1778 ms before the change and 63 ms after it. One run each, on a busy machine, so read it as a difference in kind and not as a benchmark.
- **2026-12-26, closing the pipe is the stop signal.** It needs no message, cannot block, and also ends workers whose parent was killed.
- **2026-12-26, three modes in the comparison.** Lockstep on this engine separates the cost of checkpoints from the gain of the batching rule. Without it a slow engine with a good rule and a fast engine with a poor rule look the same.
- **2026-12-26, the exact crash equivalence test uses one environment.** With several environments and a shared step budget, how far each one gets depends on timing. A second test covers three environments with random crashes and compares the episodes both runs finished.
- **2026-12-26, RLlib is measured through its own env runner on our environments.** RLlib 2.61 builds its vector environments with `gymnasium.make_vec`, so its sampler is lockstep like the baseline, plus RLlib's connectors and episode objects. It builds every environment from one factory and cannot give each its own delay, so the comparison hands it a ready `AsyncVectorEnv` through its vector entry point. RLlib pins `gymnasium==1.2.2`, and the lock file uses that version throughout so that every row runs the same Gymnasium.
- **2026-12-26, a worker can host several environments, and marks which one it is running.** Records of one command travel together but none waits more than 1 ms, so a slow neighbour does not delay a finished environment's record. The mark is a row in shared memory because a process that dies hard cannot say who was at fault. Environments that were only sharing the process resume or restart too, but do not count as failing.
