import unittest

import numpy as np
from journey_gym import JourneyEnv
from journey_gym.env import atlas
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv


class ParallelTests(unittest.TestCase):
    def test_seeded_rollout_and_auto_reset(self):
        serial = DummyVecEnv([JourneyEnv] * 2)
        self.addCleanup(serial.close)
        parallel = SubprocVecEnv([JourneyEnv] * 2)
        self.addCleanup(parallel.close)

        start = atlas()[0]["held"][0]
        for env in (serial, parallel):
            env.seed(23)
            env.set_options([{"route": [start], "horizon": 1}, {}])
        np.testing.assert_array_equal(serial.reset(), parallel.reset())

        actions = np.zeros((2, 10), np.float32)
        actions[1, 0] = -1
        for tick in range(5):
            obs, rewards, done, infos = serial.step(actions)
            other_obs, other_rewards, other_done, other_infos = parallel.step(actions)
            np.testing.assert_array_equal(obs, other_obs)
            np.testing.assert_array_equal(rewards, other_rewards)
            np.testing.assert_array_equal(done, other_done)
            if tick == 0:
                self.assertTrue(done[0])
                self.assertTrue(other_infos[0]["TimeLimit.truncated"])
                np.testing.assert_array_equal(
                    infos[0]["terminal_observation"], other_infos[0]["terminal_observation"]
                )
