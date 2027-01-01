import unittest

import numpy as np
from journey_gym import JourneyEnv
from journey_gym.buffers import DrivingBatch


class LocalBuffers:
    def __init__(self, buf):
        self.observations = np.empty((self.num_agents, 200), np.float32)
        self.rewards = np.empty(self.num_agents, np.float32)
        self.terminals, self.truncations, self.masks = np.empty((3, self.num_agents), bool)


class Batch(DrivingBatch, LocalBuffers):
    def set_spaces(self, world):
        self.single_action_space = world.action_space


class BatchTests(unittest.TestCase):
    def test_buffers(self):
        env = Batch(count=2)
        self.addCleanup(env.close)
        batch, _ = env.reset(seed=23)
        with JourneyEnv() as world:
            np.testing.assert_array_equal(batch[0], world.reset(seed=23)[0])
            with self.assertRaises(ValueError):
                env.step([1, 2])
            for _ in range(5):
                actions = np.zeros((2, 10), np.float32)
                actions[1, 0] = -1
                new, rewards, *_ = env.step(actions)
                obs, reward, *_ = world.step(actions[0])
                self.assertIs(batch, new)
                np.testing.assert_array_equal(obs, new[0])
                self.assertAlmostEqual(reward, rewards[0])
