"""Shows the Gymnasium behaviour described in docs/upstream.md."""

import multiprocessing
import os
import time

import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv


class Dies(gym.Wrapper):
    def step(self, action):
        os._exit(1)


def good():
    return gym.make("CartPole-v1")


def bad():
    return Dies(gym.make("CartPole-v1"))


def main() -> None:
    print("gymnasium", gym.__version__)
    for name, fns in {"first": [bad, good, good], "second": [good, bad, good]}.items():
        envs = AsyncVectorEnv(fns, context="spawn")
        envs.reset(seed=0)
        try:
            envs.step(envs.action_space.sample())
        except (EOFError, OSError) as exc:
            print(f"{name} worker died: step raised {exc!r}")
        time.sleep(1)  # the healthy workers finish their step
        try:
            envs.close(terminate=True)
        except (EOFError, OSError) as exc:
            print(f"{name} worker died: close raised {exc!r}")
        left = multiprocessing.active_children()
        print(f"{name} worker died: {len(left)} workers still running after close")
        for process in left:
            process.kill()


if __name__ == "__main__":
    main()
