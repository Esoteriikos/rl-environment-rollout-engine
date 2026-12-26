import json

import numpy as np
import pytest

from rollout.replay import ReplayReader, ReplayWriter, Transition


def step(env_id: int, episode: int, i: int, last: bool = False) -> Transition:
    return Transition(
        obs=np.array([env_id, i], np.float32),
        next_obs=np.array([env_id, i + 1], np.float32),
        action=np.array(i % 2),
        reward=1.0,
        terminated=last,
        truncated=False,
        env_id=env_id,
        episode_index=episode,
        step=i,
    )


def test_interleaved_episodes_survive_chunk_boundaries(tmp_path) -> None:
    with ReplayWriter(tmp_path / "r", (2,), np.float32, (), np.int64, chunk_steps=4) as w:
        for i in range(5):
            for env_id in (0, 1):
                w.append(step(env_id, 0, i, last=i == 4), episode_id=env_id)
        for env_id in (0, 1):
            w.end_episode(
                episode_id=env_id,
                env_id=env_id,
                episode_index=0,
                first_row=env_id,
                length=5,
                episode_return=5.0,
                end_reason="terminated",
            )
    chunks = sorted((tmp_path / "r" / "chunks").iterdir())
    assert [json.loads((c / "chunk.json").read_text())["filled"] for c in chunks] == [4, 4, 2]
    assert all(np.load(c / "obs.npy").shape == (4, 2) for c in chunks)
    episodes = ReplayReader(tmp_path / "r").episodes()
    assert [int(e["env_id"][0]) for e in episodes] == [0, 1]
    for e in episodes:
        assert e["step"].tolist() == [0, 1, 2, 3, 4]
        assert e["index"]["length"] == 5
        np.testing.assert_array_equal(e["next_obs"][:-1], e["obs"][1:])


def test_a_used_directory_is_refused(tmp_path) -> None:
    (tmp_path / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        ReplayWriter(tmp_path, (2,), np.float32, (), np.int64)


def test_an_empty_replay_reads_back_empty(tmp_path) -> None:
    ReplayWriter(tmp_path / "r", (2,), np.float32, (), np.int64).close()
    assert ReplayReader(tmp_path / "r").episodes() == []
