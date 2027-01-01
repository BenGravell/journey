"""Optional adapter for OpenGigaFlow's continuous vector API."""

import numpy as np
import opengigaflow

from .buffers import DrivingBatch
from .env import ACTIONS


class GigaJourney(DrivingBatch, opengigaflow.VecEnv):
    def set_spaces(self, world):
        box = opengigaflow.spaces.Box
        self.single_observation_space = box(-1, 1, world.observation_space.shape, np.float32)
        self.single_action_space = box(-1, 1, (len(ACTIONS),), np.float32)

    def indices(self, actions):
        if not self.action_space.contains(actions) or not np.isfinite(actions).all():
            raise ValueError("Expected bounded float32 action scores per agent")
        mask = np.stack([world.action_masks() for world in self.worlds])
        return np.where(mask, actions, -np.inf).argmax(axis=1)
