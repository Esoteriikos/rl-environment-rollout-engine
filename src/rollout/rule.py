"""When to run the policy: rules that turn what is ready into a batch decision."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Protocol


class BatchRule(Protocol):
    def plan(
        self, ready: Mapping[int, float], pending: Mapping[int, float], now: float, idle: float
    ) -> tuple[int, float | None]:
        """Return ``(min_batch, max_wait)`` for the batch being formed.

        ready:
            slot to the time its observation was finished.
        pending:
            slot to the time its current step was handed out.
        idle:
            seconds the policy has been waiting for this batch.

        The batch runs when ``min_batch`` environments are ready, or once the oldest
        ready one has waited ``max_wait`` seconds. None means no limit.
        """
        ...

    def observe_step(self, slot: int, seconds: float) -> None:
        """An environment took ``seconds`` from being handed an action to being ready."""

    def observe_batch(self, size: int, seconds: float) -> None:
        """A batch of ``size`` kept the policy side busy for ``seconds``."""


class FixedRule:
    """The same minimum batch and maximum wait for the whole run."""

    def __init__(self, min_batch: int = 1, max_wait: float | None = 0.0) -> None:
        if min_batch < 1:
            raise ValueError("min_batch must be >= 1")
        self.min_batch = min_batch
        self.max_wait = max_wait

    def plan(
        self, ready: Mapping[int, float], pending: Mapping[int, float], now: float, idle: float
    ) -> tuple[int, float | None]:
        return self.min_batch, self.max_wait

    def observe_step(self, slot: int, seconds: float) -> None:
        pass

    def observe_batch(self, size: int, seconds: float) -> None:
        pass

    def __str__(self) -> str:
        wait = "no limit" if self.max_wait is None else f"{self.max_wait * 1000:g} ms"
        return f"fixed, min batch {self.min_batch}, max wait {wait}"


class PolicyCost:
    """Running estimate of batch time as ``fixed + per_item * size``.

    Exponentially weighted least squares, so it follows a change of network or load.
    """

    def __init__(self, decay: float = 0.98) -> None:
        self.decay = decay
        self._n = self._x = self._y = self._xx = self._xy = 0.0

    def add(self, size: int, seconds: float) -> None:
        d = self.decay
        self._n = d * self._n + 1
        self._x = d * self._x + size
        self._y = d * self._y + seconds
        self._xx = d * self._xx + size * size
        self._xy = d * self._xy + size * seconds

    def fit(self) -> tuple[float, float]:
        if self._n == 0:
            return 0.0, 0.0
        x, y = self._x / self._n, self._y / self._n
        var = self._xx / self._n - x * x
        per_item = (self._xy / self._n - x * y) / var if var > 1e-9 else 0.0
        # Neither part of the cost can be negative, whatever the noise says.
        per_item = min(max(per_item, 0.0), y / x)
        return y - per_item * x, per_item


class AdaptiveRule:
    """Hold a batch only while that is expected to save more waiting than it causes.

    Running now makes every environment that finishes during the batch wait for the
    batch to end. Holding until the next ``j`` environments finish makes the ready ones
    wait instead. The rule predicts when each pending environment will finish, from its
    own measured step times, adds up the waiting of all environments for each ``j``, and
    picks the smallest. It never holds longer than one batch takes, because by then
    running at once would have been over.

    overdue:
        An environment past its predicted finish is expected this many standard
        deviations from now.
    decay:
        Weight of each new step in an environment's mean and variance.
    """

    def __init__(self, overdue: float = 0.5, decay: float = 0.05) -> None:
        self.overdue = overdue
        self.decay = decay
        self.cost = PolicyCost()
        self._mean: dict[int, float] = {}
        self._var: dict[int, float] = {}

    def observe_step(self, slot: int, seconds: float) -> None:
        mean = self._mean.get(slot)
        if mean is None:
            self._mean[slot] = seconds
            self._var[slot] = (seconds / 4) ** 2
            return
        delta = seconds - mean
        self._mean[slot] = mean + self.decay * delta
        self._var[slot] += self.decay * (delta * delta - self._var[slot])

    def observe_batch(self, size: int, seconds: float) -> None:
        self.cost.add(size, seconds)

    def remaining(self, slot: int, elapsed: float) -> float:
        """Expected seconds until ``slot`` is ready. Zero while nothing is known."""
        mean = self._mean.get(slot)
        if mean is None:
            return 0.0
        return max(mean - elapsed, self.overdue * math.sqrt(self._var[slot]))

    def plan(
        self, ready: Mapping[int, float], pending: Mapping[int, float], now: float, idle: float
    ) -> tuple[int, float | None]:
        b, n = len(ready), len(pending)
        fixed, per_item = self.cost.fit()
        if not n:
            return b, 0.0
        left = sorted(self.remaining(slot, now - since) for slot, since in pending.items())
        before = [0.0]  # before[k] is the sum of the k smallest
        for d in left:
            before.append(before[-1] + d)
        best, best_j, best_hold = math.inf, 0, 0.0
        late = 0
        for j in range(n + 1):
            hold = left[j - 1] if j else 0.0
            busy = fixed + per_item * (b + j)
            if j and idle + hold > busy:
                break
            end = hold + busy
            while late < n and left[late] < end:
                late += 1
            k = max(late, j)
            waiting = (b + j) * hold - before[j] + (k - j) * end - (before[k] - before[j])
            if waiting < best:
                best, best_j, best_hold = waiting, j, hold
        return b + best_j, now - min(ready.values()) + best_hold

    def __str__(self) -> str:
        fixed, per_item = self.cost.fit()
        return f"adaptive, batch cost {fixed * 1000:.2f} ms + {per_item * 1e6:.0f} us per item"
