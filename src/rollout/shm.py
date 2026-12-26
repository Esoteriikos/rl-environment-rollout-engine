"""NumPy arrays backed by ``multiprocessing.shared_memory``."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from multiprocessing import shared_memory

import numpy as np


@dataclass(frozen=True)
class SharedSpec:
    """Everything a worker needs to attach to an array the collector created."""

    name: str
    shape: tuple[int, ...]
    dtype: str

    @property
    def nbytes(self) -> int:
        return max(1, int(np.prod(self.shape)) * np.dtype(self.dtype).itemsize)


class SharedArray:
    """A NumPy array in shared memory. The creator owns the block and unlinks it on close."""

    def __init__(self, shm: shared_memory.SharedMemory, spec: SharedSpec, owner: bool) -> None:
        self._shm = shm
        self.spec = spec
        self.owner = owner
        self.array: np.ndarray = np.ndarray(spec.shape, dtype=np.dtype(spec.dtype), buffer=shm.buf)

    @classmethod
    def create(cls, shape: tuple[int, ...], dtype: np.dtype | str) -> SharedArray:
        dtype = np.dtype(dtype)
        nbytes = max(1, int(np.prod(shape)) * dtype.itemsize)
        shm = shared_memory.SharedMemory(create=True, size=nbytes)
        spec = SharedSpec(name=shm.name, shape=tuple(shape), dtype=dtype.str)
        arr = cls(shm, spec, owner=True)
        arr.array[...] = 0
        return arr

    @classmethod
    def attach(cls, spec: SharedSpec) -> SharedArray:
        # Spawned workers share the creator's resource tracker, which holds one entry per
        # block. The creator's unlink clears it, so an attaching process must not.
        shm = shared_memory.SharedMemory(name=spec.name)
        return cls(shm, spec, owner=False)

    def close(self) -> None:
        # Drop the view before closing the buffer, or BufferError on Windows.
        self.array = np.ndarray((0,), dtype=np.dtype(self.spec.dtype))
        self._shm.close()
        if self.owner:
            with contextlib.suppress(FileNotFoundError):
                self._shm.unlink()
