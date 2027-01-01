"""Stable-Baselines3 vector API with one batched simulator call per step."""

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

from .bridge import make_bridge
from .env import ACTIONS, JourneyEnv


class JourneyVecEnv(DummyVecEnv):
    def __init__(self, count, *, workers=1, **kwargs):
        if count < 1:
            raise ValueError("count must be positive")
        self.bridge = make_bridge(ACTIONS, count, workers)
        try:
            super().__init__(
                [lambda i=i: JourneyEnv(bridge=self.bridge, slot=i, **kwargs) for i in range(count)]
            )
        except BaseException:
            self.bridge.close()
            raise

    def step_wait(self):
        if len(self.actions) != self.num_envs:
            raise ValueError("Expected one action per environment")
        commands = [env._command(a) for env, a in zip(self.envs, self.actions, strict=True)]
        replies = self.bridge.batch(commands)
        observations, rewards, dones, infos = [], [], [], []
        for i, (env, reply) in enumerate(zip(self.envs, replies, strict=True)):
            obs, reward, terminated, truncated, info = env._accept(
                reply, ACTIONS[int(self.actions[i])]
            )
            done = terminated or truncated
            info["TimeLimit.truncated"] = truncated and not terminated
            if done:
                info["terminal_observation"] = obs
                obs, self.reset_infos[i] = env.reset()
            observations.append(obs)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)
        return (
            np.stack(observations),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(dones),
            infos,
        )

    def close(self):
        super().close()
        self.bridge.close()
