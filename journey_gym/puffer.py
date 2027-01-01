"""Optional adapter for PufferDrive's Python PufferLib fork."""

import pufferlib

from .buffers import DrivingBatch


class PufferJourney(DrivingBatch, pufferlib.PufferEnv):
    def set_spaces(self, world):
        self.single_observation_space = world.observation_space
        self.single_action_space = world.action_space

    def indices(self, actions):
        if actions.shape != (self.num_agents,):
            raise ValueError("Expected one discrete index per agent")
        return actions
