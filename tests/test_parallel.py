import importlib.util
import unittest

import numpy as np
from journey_gym import ACTIONS, JourneyEnv
from journey_gym.env import COAST
from journey_gym.vector import JourneyVecEnv


class ParallelTests(unittest.TestCase):
    def test_worker_order_and_resets(self):
        with self.assertRaises(ValueError):
            JourneyVecEnv(1, workers=2)
        envs = []
        for workers in (1, 2):
            env = JourneyVecEnv(3, workers=workers, legs=(0, 2, 8), max_steps=4)
            self.addCleanup(env.close)
            env.seed(23)
            envs.append(env)
        np.testing.assert_array_equal(envs[0].reset(), envs[1].reset())
        for tick in range(10):
            results = [env.step(np.array([tick, 0, COAST])) for env in envs]
            for a, b in zip(results[0][:3], results[1][:3], strict=True):
                np.testing.assert_array_equal(a, b)
        self.assertEqual(*[[world.recording() for world in env.envs] for env in envs])

    @unittest.skipUnless(importlib.util.find_spec("pufferlib"), "requires PufferDrive fork")
    def test_puffer_buffers(self):
        from journey_gym.puffer import PufferJourney

        env = PufferJourney(count=2, max_steps=2)
        self.addCleanup(env.close)
        env.async_reset(seed=23)
        with JourneyEnv(max_steps=2) as world:
            obs, _ = world.reset(seed=23)
            np.testing.assert_array_equal(obs, env.recv()[0][0])
            for _i in range(3):
                env.send(np.array([COAST, 0]))
                batch, rewards, terminated, truncated, infos, ids, masks = env.recv()
                obs, reward, _, done, _ = world.step(COAST)
                if done:
                    obs, _ = world.reset()
                self.assertEqual(done, truncated[0])
                self.assertEqual(len(infos), 2 if done else 0)
                self.assertAlmostEqual(reward, rewards[0], places=5)
                np.testing.assert_array_equal(obs, batch[0])
                self.assertTrue(masks.all())

    @unittest.skipUnless(importlib.util.find_spec("opengigaflow"), "requires OpenGigaFlow")
    def test_giga_serial(self):
        import opengigaflow.vector
        from journey_gym.giga import GigaJourney

        env = opengigaflow.vector.make(
            GigaJourney, env_kwargs=dict(count=2, max_steps=2), backend="Serial", num_envs=2
        )
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=23)
        self.assertEqual(obs.shape, (4, 104))
        actions = np.zeros((4, len(ACTIONS)), dtype=np.float32)
        actions[:, COAST] = 1
        for tick in range(3):
            new, rewards, terminals, truncated, infos = env.step(actions)
            self.assertTrue(np.shares_memory(obs, new))
            self.assertTrue(np.isfinite(rewards).all())
            self.assertEqual(len(infos), 4 if tick == 1 else 0)
            self.assertTrue((truncated == (tick == 1)).all())
        self.assertEqual(env.envs[0].worlds[0].recording()["actions"], [ACTIONS[COAST]])
