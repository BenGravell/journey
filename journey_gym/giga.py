"""Optional adapter for OpenGigaFlow's continuous vector API."""

import numpy as np
import opengigaflow

from .buffers import DrivingBatch


class GigaJourney(DrivingBatch, opengigaflow.VecEnv):
    def set_spaces(self, world):
        box = opengigaflow.spaces.Box
        self.single_observation_space = box(
            -np.inf, np.inf, world.observation_space.shape, np.float32
        )
        self.single_action_space = box(-1, 1, (10,), np.float32)
