"""Shared buffer protocol for the optional driving research backends."""

import numpy as np

from .env import JourneyEnv


class DrivingBatch:
    """One independent Journey world per agent, with same-step autoreset."""

    def __init__(self, count=4, *, buf=None, seed=None, **options):
        self.num_agents = count
        self.seed_on_reset = seed
        self.worlds = [JourneyEnv(**options) for _ in range(count)]
        if count < 1:
            raise ValueError("count must be positive")
        self.set_spaces(self.worlds[0])
        super().__init__(buf)

    def reset(self, seed=None):
        if seed is None:
            seed = self.seed_on_reset
        self.seed_on_reset = None
        self.masks.fill(True)
        self.rewards.fill(0)
        self.terminals.fill(False)
        self.truncations.fill(False)
        self.returns = np.zeros(self.num_agents)
        for i, world in enumerate(self.worlds):
            self.observations[i], _ = world.reset(seed=None if seed is None else int(seed) + i)
        return self.observations, []

    def step(self, actions):

        actions = np.asarray(actions, dtype=np.float32)
        if (
            actions.shape != (self.num_agents, 10)
            or not np.isfinite(actions).all()
            or np.any(np.abs(actions) > 1)
        ):
            raise ValueError("Expected ten bounded controls per agent")
        infos = []
        for i, world in enumerate(self.worlds):
            obs, reward, terminated, truncated, info = world.step(actions[i])
            self.rewards[i] = reward
            self.returns[i] += reward
            self.terminals[i] = terminated
            self.truncations[i] = truncated
            if terminated or truncated:
                infos.append(
                    {
                        "agent": i,
                        "return": float(self.returns[i]),
                        "distance_m": info["progress"],
                        "collision": int(info["reason"] == "collision"),
                    }
                )
                self.returns[i] = 0
                obs, _ = world.reset()
            self.observations[i] = obs
        return self.observations, self.rewards, self.terminals, self.truncations, infos

    def close(self):
        for world in self.worlds:
            world.close()
