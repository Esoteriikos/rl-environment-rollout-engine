"""Trajectory storage: fixed-shape NumPy chunks on disk plus an episode index.

Layout of a replay directory::

    meta.json                  spaces, chunk size, totals (written on close)
    episodes.jsonl             one row per episode: id, env, index, length, return, reason
    chunks/000000/obs.npy      one .npy memmap per field, ``chunk_steps`` rows each
    chunks/000000/chunk.json   how many rows are filled (written when the chunk is done)

Rows of different environments interleave; ``episode_id`` and ``step`` tie them back
together. ``end_reason`` is ``terminated``, ``truncated``, ``crash`` or ``hang`` (the
worker died or was stopped, and the episode could not resume), or ``incomplete``
(collection stopped mid-episode).

A collector that is killed leaves no ``meta.json`` and no ``chunk.json`` for its last
chunk. Its rows are still readable: ``written`` is set last in each row, and the reader
stops at the first row without it.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FIELDS_FIXED: dict[str, np.dtype] = {
    "reward": np.dtype(np.float32),
    "terminated": np.dtype(np.bool_),
    "truncated": np.dtype(np.bool_),
    "env_id": np.dtype(np.int32),
    "episode_id": np.dtype(np.int64),
    "episode_index": np.dtype(np.int64),
    "step": np.dtype(np.int32),
    "written": np.dtype(np.bool_),
}


@dataclass
class Transition:
    obs: np.ndarray
    next_obs: np.ndarray
    action: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    env_id: int
    episode_index: int
    step: int

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


class ReplayWriter:
    def __init__(
        self,
        path: str | Path,
        obs_shape: tuple[int, ...],
        obs_dtype: np.dtype | str,
        action_shape: tuple[int, ...],
        action_dtype: np.dtype | str,
        chunk_steps: int = 4096,
    ) -> None:
        if chunk_steps < 1:
            raise ValueError("chunk_steps must be >= 1")
        self.path = Path(path)
        if self.path.exists() and any(self.path.iterdir()):
            raise FileExistsError(f"{self.path} is not empty; choose a new replay directory")
        (self.path / "chunks").mkdir(parents=True)
        self.chunk_steps = chunk_steps
        self._shapes: dict[str, tuple[tuple[int, ...], np.dtype]] = {
            "obs": (tuple(obs_shape), np.dtype(obs_dtype)),
            "next_obs": (tuple(obs_shape), np.dtype(obs_dtype)),
            "action": (tuple(action_shape), np.dtype(action_dtype)),
            **{k: ((), v) for k, v in FIELDS_FIXED.items()},
        }
        self.rows = 0
        self.episodes = 0
        self._chunk_idx = -1
        self._filled = 0
        self._cur: dict[str, np.memmap] = {}
        self._episodes_file = open(self.path / "episodes.jsonl", "w", encoding="utf-8")  # noqa: SIM115
        self._closed = False

    def _open_chunk(self) -> None:
        self._chunk_idx += 1
        d = self.path / "chunks" / f"{self._chunk_idx:06d}"
        d.mkdir()
        self._cur = {
            name: np.lib.format.open_memmap(
                d / f"{name}.npy", mode="w+", dtype=dtype, shape=(self.chunk_steps, *shape)
            )
            for name, (shape, dtype) in self._shapes.items()
        }
        self._filled = 0

    def _close_chunk(self) -> None:
        if not self._cur:
            return
        # No flush: that waits for the disk, and the policy would wait with it. The pages
        # belong to the operating system already and outlive this process.
        d = self.path / "chunks" / f"{self._chunk_idx:06d}"
        (d / "chunk.json").write_text(json.dumps({"filled": self._filled}), encoding="utf-8")
        self._cur = {}

    def append(self, t: Transition, episode_id: int) -> int:
        """Write one transition; return its global row index."""
        if self._closed:
            raise RuntimeError("writer is closed")
        if not self._cur or self._filled >= self.chunk_steps:
            self._close_chunk()
            self._open_chunk()
        i = self._filled
        c = self._cur
        c["obs"][i] = t.obs
        c["next_obs"][i] = t.next_obs
        c["action"][i] = t.action
        c["reward"][i] = t.reward
        c["terminated"][i] = t.terminated
        c["truncated"][i] = t.truncated
        c["env_id"][i] = t.env_id
        c["episode_id"][i] = episode_id
        c["episode_index"][i] = t.episode_index
        c["step"][i] = t.step
        c["written"][i] = True
        self._filled += 1
        self.rows += 1
        return self.rows - 1

    def end_episode(
        self,
        *,
        episode_id: int,
        env_id: int,
        episode_index: int,
        first_row: int,
        length: int,
        episode_return: float,
        end_reason: str,
    ) -> None:
        row = {
            "episode_id": episode_id,
            "env_id": env_id,
            "episode_index": episode_index,
            "first_row": first_row,
            "length": length,
            "return": episode_return,
            "end_reason": end_reason,
        }
        self._episodes_file.write(json.dumps(row) + "\n")
        self._episodes_file.flush()
        self.episodes += 1

    def close(self) -> None:
        if self._closed:
            return
        self._close_chunk()
        self._episodes_file.flush()
        self._episodes_file.close()
        meta = {
            "chunk_steps": self.chunk_steps,
            "num_chunks": self._chunk_idx + 1,
            "rows": self.rows,
            "episodes": self.episodes,
            "fields": {
                name: {"shape": list(shape), "dtype": dtype.str}
                for name, (shape, dtype) in self._shapes.items()
            },
        }
        (self.path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self._closed = True

    def __enter__(self) -> ReplayWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class ReplayReader:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.closed = (self.path / "meta.json").exists()
        self.chunk_dirs = sorted(p for p in (self.path / "chunks").iterdir() if p.is_dir())
        self._filled = [self._count(d) for d in self.chunk_dirs]

    @staticmethod
    def _count(chunk: Path) -> int:
        done = chunk / "chunk.json"
        if done.exists():
            return int(json.loads(done.read_text(encoding="utf-8"))["filled"])
        try:
            written = np.load(chunk / "written.npy", mmap_mode="r")
        except (OSError, ValueError, EOFError):
            return 0  # killed while the files of this chunk were being created
        return len(written) if written.all() else int(np.argmin(written))

    def field(self, name: str) -> np.ndarray:
        parts = []
        for d, filled in zip(self.chunk_dirs, self._filled, strict=True):
            if not filled:
                continue
            arr = np.load(d / f"{name}.npy", mmap_mode="r")
            parts.append(np.asarray(arr[:filled]))
        if not parts:
            return np.empty((0,))
        return np.concatenate(parts, axis=0)

    def transitions(self) -> dict[str, np.ndarray]:
        names = ["obs", "next_obs", "action", *FIELDS_FIXED]
        return {n: self.field(n) for n in names}

    def episode_rows(self) -> list[dict[str, Any]]:
        p = self.path / "episodes.jsonl"
        if not p.exists():
            return []
        with open(p, encoding="utf-8") as f:
            # A killed collector can leave half a line at the end.
            return [json.loads(line) for line in f if line.endswith("\n")]

    def episodes(self) -> list[dict[str, Any]]:
        """Episodes as dicts of arrays ordered by step, with the index row attached,
        sorted by (env_id, episode_index)."""
        data = self.transitions()
        if not len(data["step"]):
            return []
        order = np.lexsort((data["step"], data["episode_index"], data["env_id"]))
        data = {name: arr[order] for name, arr in data.items()}
        starts = np.flatnonzero(np.diff(data["episode_id"])) + 1
        bounds = [0, *starts.tolist(), len(order)]
        rows = {r["episode_id"]: r for r in self.episode_rows()}
        out: list[dict[str, Any]] = []
        for lo, hi in itertools.pairwise(bounds):
            ep: dict[str, Any] = {name: arr[lo:hi] for name, arr in data.items()}
            ep["index"] = rows.get(int(ep["episode_id"][0]))
            out.append(ep)
        return out
