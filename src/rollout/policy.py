"""Policies: anything with ``act(batch_obs) -> batch_actions``, and the CUDA one."""

from __future__ import annotations

from typing import Protocol

import gymnasium as gym
import numpy as np
import torch
from torch import nn


class Policy(Protocol):
    def act(self, obs: np.ndarray) -> np.ndarray:
        """Map a batch of observations (axis 0) to a batch of actions."""
        ...


def output_dim(action_space: gym.Space) -> int:
    """Network outputs needed: one logit per discrete action, one mean per Box dimension."""
    if isinstance(action_space, gym.spaces.Discrete):
        return int(action_space.n)
    if isinstance(action_space, gym.spaces.Box):
        return int(np.prod(action_space.shape))
    raise TypeError(f"unsupported action space {action_space!r}: use Discrete or Box")


class MLP(nn.Module):
    """Flatten, then ``layers`` hidden layers. Integer observations (images) scale to [0, 1]."""

    def __init__(
        self, observation_space: gym.Space, action_space: gym.Space, hidden: int, layers: int
    ) -> None:
        super().__init__()
        assert observation_space.shape is not None
        dim = int(np.prod(observation_space.shape))
        mods: list[nn.Module] = [nn.Flatten()]
        for _ in range(layers):
            mods += [nn.Linear(dim, hidden), nn.ReLU()]
            dim = hidden
        mods.append(nn.Linear(dim, output_dim(action_space)))
        self.net = nn.Sequential(*mods)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.float() if obs.is_floating_point() else obs.float() / 255.0
        return self.net(x)


def select_actions(
    output: torch.Tensor,
    action_space: gym.Space,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Turn network output into actions, on whatever device ``output`` lives.

    Discrete: the largest logit, or a draw from the softmax when ``generator`` is given.
    Box: tanh squashed into the bounds, or the raw output for unbounded dimensions.
    """
    if isinstance(action_space, gym.spaces.Discrete):
        if generator is None:
            choice = output.argmax(dim=1)
        else:
            probs = torch.softmax(output.float(), dim=1)
            choice = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        return choice + int(action_space.start)
    if isinstance(action_space, gym.spaces.Box):
        if generator is not None:
            raise ValueError("sampling is supported for Discrete action spaces only")
        bounded = torch.as_tensor(action_space.is_bounded(), device=output.device)
        if bounded:
            low = torch.as_tensor(action_space.low, device=output.device, dtype=output.dtype)
            high = torch.as_tensor(action_space.high, device=output.device, dtype=output.dtype)
            unit = (torch.tanh(output) + 1) / 2
            output = low.reshape(-1) + unit * (high - low).reshape(-1)
        return output.reshape(len(output), *action_space.shape)
    raise TypeError(f"unsupported action space {action_space!r}: use Discrete or Box")


class CudaPolicy:
    """Run a ``torch.nn.Module`` on a CUDA device.

    Batches vary in size, so observations are staged in one page-locked buffer sized for
    the largest batch and copied to the device from there. ``act`` returns once the
    actions are back in host memory, so its duration is the policy's real busy time.
    """

    def __init__(
        self,
        module: nn.Module,
        observation_space: gym.Space,
        action_space: gym.Space,
        *,
        max_batch: int,
        device: str = "cuda",
        sample: bool = False,
        seed: int = 0,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"CudaPolicy needs a CUDA device, got {device!r}")
        if not torch.cuda.is_available():
            raise RuntimeError(
                "PyTorch cannot see a CUDA device. Check `nvidia-smi`, and install the CUDA "
                "build of PyTorch with `uv sync --extra cuda`."
            )
        self.module = module.to(self.device).eval()
        self.action_space = action_space
        dtype = torch.from_numpy(np.empty(0, dtype=observation_space.dtype)).dtype
        assert observation_space.shape is not None
        self._staging = torch.empty(
            (max_batch, *observation_space.shape), dtype=dtype, pin_memory=True
        )
        self._staging_np = self._staging.numpy()
        self._generator = None
        if sample:
            self._generator = torch.Generator(device=self.device).manual_seed(seed)

    @torch.inference_mode()
    def act(self, obs: np.ndarray) -> np.ndarray:
        n = len(obs)
        self._staging_np[:n] = obs
        x = self._staging[:n].to(self.device, non_blocking=True)
        actions = select_actions(self.module(x), self.action_space, generator=self._generator)
        return actions.cpu().numpy().astype(self.action_space.dtype, copy=False)
