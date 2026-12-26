# Fix to send upstream

## Gymnasium: `AsyncVectorEnv.close(terminate=True)` leaves workers running when the first worker died

**Seen on** Gymnasium 1.4.0 with Python 3.13, on Windows 11 and on Ubuntu (GitHub-hosted runner). Found while writing the comparison in `src/rollout/compare.py`.

**What happens.** A worker process dies during `step`, for example from a crash in native code. `step` raises `EOFError`. The caller then calls `close(terminate=True)`. If the dead worker is the first one and the others have finished their step, `close` raises `BrokenPipeError` on Windows or `EOFError` on Linux, and the other workers keep running.

**Why.** `close_extras` first waits for the pending call:

```python
timeout = 0 if terminate else timeout
try:
    if self._state != AsyncState.DEFAULT:
        ...
        function = getattr(self, f"{self._state.value}_wait")
        function(timeout)
except multiprocessing.TimeoutError:
    terminate = True
```

`step_wait` polls the pipes in order. When the dead worker is not the first, the first pipe is already empty, the poll times out, and termination goes ahead. When the dead worker is the first, the poll or the read fails with an error that is not a `TimeoutError`, and it leaves `close_extras` before any process is terminated.

**Reproduce** with [`upstream_repro.py`](upstream_repro.py):

```bash
uv run --isolated --no-project --with gymnasium==1.4.0 python docs/upstream_repro.py
```

With the first worker dead, `close` raises and 2 workers are still running. With the second one dead, none are.

**Suggested change.** Treat a broken pipe like a timeout, since the pending call can no longer complete:

```python
except (multiprocessing.TimeoutError, EOFError, OSError):
    terminate = True
```

and add a test with the dead worker in the first position.
