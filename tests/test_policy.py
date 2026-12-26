import gymnasium as gym
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rollout.policy import MLP, CudaPolicy, select_actions  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
VECTOR = gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
IMAGE = gym.spaces.Box(0, 255, shape=(3, 8, 8), dtype=np.uint8)
ARM = gym.spaces.Box(np.array([-2.0, 0.0]), np.array([2.0, 1.0]), dtype=np.float32)


def test_mlp_output_width_follows_the_action_space() -> None:
    assert MLP(VECTOR, gym.spaces.Discrete(5), 16, 2)(torch.zeros(3, 4)).shape == (3, 5)
    assert MLP(IMAGE, ARM, 16, 1)(torch.zeros(3, 3, 8, 8, dtype=torch.uint8)).shape == (3, 2)


def test_discrete_actions_use_argmax_and_the_start_offset() -> None:
    logits = torch.tensor([[0.0, 3.0, 1.0], [5.0, 0.0, 1.0]])
    assert select_actions(logits, gym.spaces.Discrete(3)).tolist() == [1, 0]
    assert select_actions(logits, gym.spaces.Discrete(3, start=10)).tolist() == [11, 10]


def test_sampling_follows_the_softmax_and_repeats_with_the_seed() -> None:
    logits = torch.log(torch.tensor([[0.1, 0.9]])).repeat(4000, 1)
    draws = [
        select_actions(logits, gym.spaces.Discrete(2), generator=torch.Generator().manual_seed(1))
        for _ in range(2)
    ]
    assert torch.equal(*draws)
    assert draws[0].float().mean().item() == pytest.approx(0.9, abs=0.03)


def test_box_actions_stay_inside_the_bounds() -> None:
    actions = select_actions(torch.tensor([[-50.0, 50.0], [0.0, 0.0]]), ARM)
    assert actions.tolist() == [[-2.0, 1.0], [0.0, 0.5]]


def test_a_non_cuda_device_is_refused() -> None:
    with pytest.raises(ValueError, match="CUDA"):
        CudaPolicy(MLP(VECTOR, ARM, 8, 1), VECTOR, ARM, max_batch=2, device="cpu")


@pytest.mark.gpu
@gpu
@pytest.mark.parametrize("space", [VECTOR, IMAGE])
def test_cuda_actions_match_the_module(space: gym.Space) -> None:
    actions = gym.spaces.Discrete(6)
    module = MLP(space, actions, 64, 2)
    obs = np.stack([space.sample() for _ in range(7)])
    expected = select_actions(module(torch.from_numpy(obs)), actions).numpy()
    policy = CudaPolicy(module, space, actions, max_batch=16)
    np.testing.assert_array_equal(policy.act(obs), expected)
    np.testing.assert_array_equal(policy.act(obs[:2]), expected[:2])


@pytest.mark.gpu
@gpu
def test_cli_collects_on_cuda(tmp_path) -> None:
    from rollout.cli import main

    out = tmp_path / "replay"
    assert main(["run", "--num-envs", "2", "--steps", "200", "--out", str(out)]) == 0
    assert (out / "metrics.json").exists()
