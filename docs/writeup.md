# Feeding a policy from slow, uneven environments

## The question

How many environment steps per second can one machine deliver to a learner when the environments are slow and uneven, and does the learner ever wait?

Gymnasium's `AsyncVectorEnv` steps environments in lockstep. One `step` call returns when the slowest environment has returned, and one dead worker ends the run. That is fine for fast, even environments. It is costly when one environment is a heavy simulator scene and another is an empty room, or when the simulator sometimes crashes.

## The design

**Batching.** The collector runs the policy on whichever environments are ready. The difficult part is choosing when to stop waiting for more. A batch of one wastes the policy, and a full batch waits for the slowest environment.

The adaptive rule keeps a running mean and variance of each environment's step time, and fits the cost of a policy batch as a fixed part plus a part per item. From these it predicts when each busy environment will finish. It then compares running now, which makes later finishers wait for the batch to end, with holding for the next few, which makes the ready ones wait. It picks the choice with the least total waiting.

The target is waiting and not policy use. A policy that runs batches of one is always busy and still slow.

**Recovery.** A worker sends a pickled copy of its environment every few steps. When a process dies, another continues from the last copy. Steps newer than that copy stay in memory until a copy covers them, so nothing written to disk ever has to be taken back. An environment that cannot be pickled loses its episode, and the index says so.

**Hangs.** A step that passes its time limit has its process ended, and then follows the same path as a crash. An episode that fails three times without progress is given up and recorded as lost, because a crash that depends only on the environment's state would repeat for ever.

**Checking.** `rollout verify` reads a replay from disk and looks for repeated steps, gaps inside an episode, skipped episode numbers, and index rows that disagree with the data. It uses only the files, so it also works after the collector was killed.

## Rejected

- **Writing steps at once and deleting them after a crash.** Deleting from files that a reader may have open is easy to get wrong. Holding back a few steps in memory is simple.
- **A fixed minimum batch and maximum wait as the default.** It needs new values for every mix of environment and policy. It remains available for comparison.
- **Keeping the policy as busy as possible.** Batches of one reach that target.
- **Starting a replacement process when a crash happens.** On a Windows laptop this held the collector for 70 to 460 ms per crash. Spare processes now wait already started.
- **Copying observations through pipes.** Large observations would be serialised twice per step.

## Results

All of these come from GitHub-hosted `ubuntu-latest` runners with 4 threads. The environments are CartPole-v1 with delays, crashes and hangs injected by `rollout.faults`. The policy is a stand-in: a small matrix product that then holds the collector's thread for a set time per batch, plus 0.02 ms per item. That makes policy cost a variable of the experiment.

Each number is the median of three runs, with the lowest and highest in brackets. The three runs landed on different processors, so read the brackets as differences between machines as much as noise. `benchmarks/summarise.py` prints these tables from the files in `results/`.

Python 3.13, Gymnasium 1.2.2. The commit and processor are on every row of the raw files. Each table comes from one command per seed, with the name of the table in place of `rule` (`fast`, `workers`, `checkpoint`, `timeout`, `limits`), or `soak` for the long runs:

```bash
uv sync --group dev
uv run python benchmarks/measure.py rule --seed 0 --out results/rule-0.csv
uv run python benchmarks/measure.py soak --scenario resume --minutes 20 --out results/soak-resume.json
```

### The batching rule

16 environments, 5 ms average delay, jitter 0.5, steps per second:

| Batch cost | Skew | AsyncVectorEnv | wait for all | run at once | half or 5 ms | adaptive |
|---|---|---|---|---|---|---|
| 1 ms | 1 | 1,233 (1,233 to 1,247) | 1,228 (1,226 to 1,242) | 2,206 (2,199 to 2,281) | 1,844 (1,834 to 1,883) | 2,201 (2,196 to 2,276) |
| 1 ms | 4 | 1,034 (1,029 to 1,047) | 1,033 (1,024 to 1,039) | 2,383 (2,380 to 2,478) | 2,004 (2,000 to 2,064) | 2,382 (2,357 to 2,470) |
| 1 ms | 16 | 786 (786 to 810) | 787 (785 to 806) | 2,842 (2,821 to 3,005) | 2,513 (2,507 to 2,593) | 2,828 (2,812 to 2,991) |
| 4 ms | 1 | 998 (996 to 1,010) | 1,001 (988 to 1,008) | 1,358 (1,358 to 1,378) | 1,303 (1,299 to 1,317) | 1,355 (1,351 to 1,378) |
| 4 ms | 4 | 861 (860 to 874) | 860 (857 to 873) | 1,384 (1,381 to 1,419) | 1,316 (1,315 to 1,332) | 1,382 (1,382 to 1,415) |
| 4 ms | 16 | 694 (686 to 706) | 691 (681 to 700) | 1,409 (1,395 to 1,449) | 1,381 (1,378 to 1,402) | 1,428 (1,422 to 1,458) |
| 10 ms | 1 | 733 (732 to 737) | 731 (726 to 736) | 732 (725 to 744) | 732 (722 to 745) | 778 (763 to 782) |
| 10 ms | 4 | 659 (652 to 663) | 658 (642 to 661) | 721 (712 to 732) | 722 (714 to 732) | 776 (769 to 779) |
| 10 ms | 16 | 553 (543 to 559) | 550 (537 to 556) | 707 (698 to 715) | 706 (699 to 714) | 831 (823 to 833) |

Three things stand out.

- Waiting for all environments on this engine matches `AsyncVectorEnv` everywhere. With delays of this size, checkpoints and bookkeeping cost nothing visible, so the rest of the gain comes from batching.
- The adaptive rule beat the fixed rule (half of the environments or 5 ms) in every setting, by 3% to 21%.
- Running at once, with no prediction at all, is as good as the adaptive rule while the policy takes 1 to 4 ms per batch. The difference there is within 2% either way. At 10 ms per batch the adaptive rule is ahead by 5% to 18%, most at high skew. Prediction pays when a batch is expensive compared with an environment step.

### Fast, even environments

16 environments with no added delay:

| Collector | Per worker | Checkpoint every | Batch cost 0.2 ms | Batch cost 1 ms |
|---|---|---|---|---|
| AsyncVectorEnv | 1 | none | 13,804 (13,045 to 14,522) | 7,858 (7,076 to 8,338) |
| engine | 1 | 1 | 8,874 (8,160 to 9,276) | 5,511 (4,916 to 6,028) |
| engine | 1 | 16 | 12,068 (11,675 to 13,304) | 7,134 (6,844 to 7,792) |
| engine | 4 | 1 | 11,156 (11,099 to 11,709) | 7,077 (6,908 to 7,218) |
| engine | 4 | 16 | 15,678 (15,366 to 17,293) | 8,688 (8,438 to 9,079) |

The first engine row is the default setting. A checkpoint every 16 steps removes most of the pickling, and four environments per process cut the traffic between processes. With both, the engine delivered more than `AsyncVectorEnv` in all three runs, by 14% with the 0.2 ms policy and 11% with the 1 ms policy at the median. `AsyncVectorEnv` uses one process per environment.

### Environments per worker

32 environments, policy 1 ms per batch:

| Added delay | Per worker | Processes | Steps/s | Worker memory |
|---|---|---|---|---|
| 0 ms | 1 | 33 | 7,523 (6,378 to 8,104) | 716 MB |
| 0 ms | 2 | 17 | 8,788 (7,181 to 9,407) | 382 MB |
| 0 ms | 4 | 9 | 9,458 (7,771 to 10,617) | 213 MB |
| 0 ms | 8 | 5 | 9,976 (8,056 to 11,309) | 128 MB |
| 0 ms | 16 | 3 | 10,086 (7,503 to 11,392) | 84 MB |
| 5 ms | 1 | 33 | 4,294 (4,098 to 4,337) | 717 MB |
| 5 ms | 2 | 17 | 3,018 (3,016 to 3,031) | 381 MB |
| 5 ms | 4 | 9 | 1,523 (1,512 to 1,527) | 213 MB |
| 5 ms | 8 | 5 | 760 (749 to 769) | 128 MB |
| 5 ms | 16 | 3 | 382 (373 to 385) | 84 MB |

Environments in one worker take turns. Without added delay that saves memory and process switches. With 5 ms of delay the turns add up, so one environment per worker is the setting for slow environments: 4,294 steps/s against 382 with 16.

The added delay is a sleep, which is why 32 processes can share 4 threads.

### Checkpoint interval

16 environments with no added delay, four per worker:

| Every | Crash probability | Steps/s | Crashes | Steps redone |
|---|---|---|---|---|
| 1 | 0.0 | 6,125 (5,682 to 6,921) | 0 | 0 |
| 1 | 0.0002 | 5,858 (4,957 to 6,117) | 8 | 0 |
| 4 | 0.0 | 7,720 (7,318 to 8,400) | 0 | 0 |
| 4 | 0.0002 | 7,021 (6,402 to 7,397) | 8 | 61 |
| 16 | 0.0 | 8,454 (7,732 to 9,153) | 0 | 0 |
| 16 | 0.0002 | 7,521 (7,042 to 7,976) | 9 | 346 |
| 64 | 0.0 | 8,732 (8,125 to 9,332) | 0 | 0 |
| 64 | 0.0002 | 7,794 (7,105 to 7,845) | 9 | 1435 |

A CartPole step takes microseconds, so the price of a checkpoint shows clearly here. Going from a checkpoint per step to one in 16 gave about 38% more steps/s. After a crash it repeats more steps: 346 for 9 crashes, against none.

### Step time limit

8 environments, 0.2% chance per step of never returning, 15 seconds:

| Limit, s | Steps/s | Hangs ended |
|---|---|---|
| none | 218 (210 to 280) | 0 |
| 2.0 | 681 (612 to 737) | 24 |
| 0.5 | 999 (905 to 1,006) | 30 |
| 0.1 | 1,096 (1,036 to 1,112) | 32 |

Without a limit, environments drop out one at a time until none is left. A lower limit replaces them sooner. Set it above the slowest step that a working environment takes.

### Size

20 ms average delay, skew 4:

| Environments | Per worker | Start-up | Descriptors | Worker memory | Steps/s |
|---|---|---|---|---|---|
| 16 | 1 | 0.9 s | 68 | 0.4 GB | 842 (835 to 859) |
| 16 | 8 | 0.2 s | 26 | 0.1 GB | 114 (112 to 119) |
| 64 | 1 | 3.1 s | 212 | 1.4 GB | 3,199 (3,145 to 3,287) |
| 64 | 8 | 0.5 s | 44 | 0.2 GB | 455 (452 to 470) |
| 128 | 1 | 6.2 s | 404 | 2.7 GB | 5,798 (5,677 to 6,168) |
| 128 | 8 | 0.9 s | 68 | 0.4 GB | 914 (902 to 925) |
| 256 | 1 | 12.3 s | 788 | 5.3 GB | 6,955 (6,684 to 8,333) |
| 256 | 8 | 1.7 s | 116 | 0.7 GB | 1,826 (1,800 to 1,846) |

Plan for about 21 MB of memory and 3 file descriptors per worker process. With the usual soft limit of 1,024 open files, raise `ulimit -n` for more than about 330 workers. If descriptors run out, the run stops with an error that names the setting.

### Long runs

16 environments, two per worker, 4 ms average delay, skew 16, jitter 1, a checkpoint every 4 steps, a time limit of 1 second:

| Run | Length | Steps | Crashes | Hangs | Episodes resumed | Episodes lost | Policy wait p99 / max | Collector memory | Descriptors | Replay problems |
|---|---|---|---|---|---|---|---|---|---|---|
| crash-storm | 20 min | 2,536,087 | 5,310 | 0 | 10,620 | 0 | 3.6 / 28 ms | 27.6 to 27.7 MB | 61 to 61 | 0 |
| restart-with-loss | 20 min | 1,974,203 | 207 | 35 | 0 | 468 | 2.3 / 21 ms | 27.2 to 27.3 MB | 61 to 61 | 0 |
| resume | 20 min | 2,712,539 | 274 | 57 | 662 | 0 | 1.1 / 14 ms | 27.5 to 27.6 MB | 61 to 61 | 0 |

- `resume` has a crash probability of 0.0001 per step and a hang probability of 0.00002.
- `crash-storm` has a crash probability of 0.002, which came to 4.4 crashes per second for 20 minutes.
- `restart-with-loss` uses the rates of `resume` with an environment that cannot be pickled. Its episodes cannot continue, and each one is in the index with `crash` or `hang` as its end.

`rollout verify` found no repeated step, no gap and no wrong index row in any of them.

Memory and descriptors were sampled every 10 seconds; the table shows the values after the first minute and at the end. Between them, the collector stayed between 27.1 and 28.3 MB across all three runs, with 60 to 66 descriptors open, while it handled 2.0 to 2.7 million steps per run.

## Found on the way

`AsyncVectorEnv.close(terminate=True)` leaves worker processes running when the first worker has died. [`upstream.md`](upstream.md) has the cause, a script that shows it, and a suggested change.
