import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from journey_gym import TASK, JourneyEnv
from journey_gym.env import atlas
from journey_gym.spo import SPO
from native.itinerary import shortest
from stable_baselines3 import PPO


class GymTests(unittest.TestCase):
    def test_observations(self):
        meta, data = atlas()
        self.assertEqual(TASK, "Journey-v0")
        with gym.make("Journey-v0") as env:
            obs, info = env.reset(seed=23)
            self.assertNotIn(info["start"], meta["held"] + [200, 837])
            self.assertEqual(obs.shape, (200,))
            self.assertEqual(env.action_space.shape, (10,))
            self.assertTrue(env.observation_space.contains(obs))
            np.testing.assert_array_equal(obs, env.reset(seed=23)[0])
            width = data[-meta["edges"] + info["start"]]
            road = obs[12:72].reshape(6, 10)
            np.testing.assert_allclose(
                road[0, 4:6] * 16, np.array([-1, int(width > 0)]) * (abs(width) / 2 - 0.9)
            )
            self.assertEqual(road[0, 8], width > 0)
            actors = obs[72:].reshape(4, 8, 4)
            self.assertEqual(actors[0, 0, 0], 1)
            self.assertGreater(actors[1, 0, 1], actors[0, 0, 1])
            with self.assertRaises(ValueError):
                env.step(1)
            with self.assertRaises(ValueError):
                env.step([0] * 9 + [np.nan])

    def test_itinerary(self):
        meta, data = atlas()
        start = meta["held"][0]
        goal = int(data[meta["edges"] * 14 + int(data[start * 14 + 9])])
        path = shortest(start, goal)
        with JourneyEnv(record=True) as env, tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                env.reset(options=dict(route=[start, start]))
            obs, _ = env.reset(seed=12, options=dict(route=path, horizon=2, vehicle="van"))
            self.assertEqual(obs[7], 1)
            for _ in range(2):
                _, _, term, trunc, _ = env.step([0] * 10)
            self.assertTrue(trunc and not term)
            file = Path(tmp) / "log.json"
            file.write_text(json.dumps(env.recording()))
            if Path("build/native/stockholm.wasm").exists():
                subprocess.run(["node", "native/verify.mjs", file], check=True)

    def test_train_reload(self):
        torch.set_num_threads(1)
        for cls in (PPO, SPO):
            with JourneyEnv() as env, tempfile.TemporaryDirectory() as tmp:
                model = cls(
                    "MlpPolicy", env, device="cpu", n_steps=16, batch_size=8, n_epochs=1, seed=23
                )
                model.learn(32)
                file = Path(tmp) / "policy.zip"
                model.save(file)
                obs, _ = env.reset(seed=23)
                action = model.predict(obs, deterministic=True)[0]
                self.assertTrue(env.action_space.contains(action))
                np.testing.assert_array_equal(
                    action, cls.load(file, device="cpu").predict(obs, deterministic=True)[0]
                )
