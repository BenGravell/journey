import json
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env as sb3_check

from journey_gym import ACTIONS, JourneyEnv
from journey_gym.policy import JourneyPolicy
from journey_gym.spo import SPO, spo_loss
from journey_gym.vector import JourneyVecEnv


class DrivingTests(unittest.TestCase):
    def test_schemas_and_api(self):
        with gym.make("Journey/Stockholm-v0") as wrapped:
            env = wrapped.unwrapped
            check_env(env, skip_render_check=True)
            sb3_check(env)
            obs, info = env.reset(seed=23)
            self.assertEqual(obs.shape, (104,))
            np.testing.assert_array_equal(obs[-len(ACTIONS) :], info["action_mask"])
            self.assertTrue(info["action_mask"][0])
            self.assertTrue(np.all(np.isfinite(obs)))

    def test_mask_fallback_and_time_limit(self):
        with JourneyEnv(legs=(2,), max_steps=1) as env:
            _, info = env.reset(seed=1)
            blocked = ACTIONS.index("a:-4:0")
            self.assertFalse(info["action_mask"][blocked])
            with self.assertRaises(ValueError):
                env.step(len(ACTIONS))
            _, reward, ended, truncated, info = env.step(blocked)
            self.assertTrue(info["invalid_action"])
            self.assertEqual(info["action_id"], "a:0:0")
            self.assertEqual(reward, sum(info["rewards"].values()))
            self.assertFalse(ended)
            self.assertTrue(truncated)
            self.assertFalse(info["action_mask"].any())
            with self.assertRaises(gym.error.ResetNeeded):
                env.step(0)

    def test_collision_and_replay(self):
        with JourneyEnv(max_steps=50) as env:
            env.reset(options={"leg": 0, "traffic_seed": 23})
            for _ in range(50):
                _, _, ended, truncated, info = env.step(ACTIONS.index("a:0:3"))
                if ended:
                    break
            self.assertTrue(ended)
            self.assertFalse(truncated)
            self.assertIn("traffic", info["collisions"])
            self.assertEqual(info["rewards"]["collision"], -100)
            log = json.loads(json.dumps(env.recording()))
            self.assertEqual(env.replay(log)["reason"], "collision")
            log["version"]["engine"] = -1
            with self.assertRaises(ValueError):
                env.replay(log)

    def test_batched_steps_match_scalar_and_autoreset(self):
        vec = JourneyVecEnv(2, max_steps=3)
        self.addCleanup(vec.close)
        with JourneyEnv(max_steps=3) as env:
            vec.seed(19)
            obs = vec.reset()
            single, _ = env.reset(seed=19)
            np.testing.assert_array_equal(obs[0], single)
            self.assertFalse(np.array_equal(obs[0], obs[1]))
            for _ in range(6):
                obs, rewards, done, info = vec.step(np.array([3, 0]))
                single, reward, _, truncated, _ = env.step(3)
                self.assertAlmostEqual(reward, float(rewards[0]), places=5)
                self.assertEqual(truncated, done[0])
                if truncated:
                    self.assertTrue(info[0]["TimeLimit.truncated"])
                    np.testing.assert_array_equal(single, info[0]["terminal_observation"])
                    single, _ = env.reset()
                np.testing.assert_array_equal(obs[0], single)
        vec.close()
        self.assertIsNotNone(vec.bridge.process.poll())

    def test_spo_objective_and_gradient(self):
        ratio = torch.tensor([1.2, 0.8, 1.4, 0.6, 1.5], dtype=torch.float64, requires_grad=True)
        advantage = torch.tensor([2.0, -2.0, 2.0, -2.0, 0.0], dtype=torch.float64)
        loss = spo_loss(ratio, advantage, 0.2)
        self.assertAlmostEqual(loss.item(), -0.08)
        loss.backward()
        np.testing.assert_allclose(ratio.grad.numpy(), [0, 0, 0.4, -0.4, 0], atol=1e-12)
        with self.assertRaises(ValueError):
            spo_loss(ratio, advantage, 0)

    def test_masked_learners_train_and_reload(self):
        torch.set_num_threads(1)
        vec = JourneyVecEnv(2, legs=(2,), max_steps=8)
        self.addCleanup(vec.close)
        for cls in (PPO, SPO):
            model = cls(
                JourneyPolicy, vec, n_steps=8, batch_size=8, n_epochs=2, seed=3, device="cpu"
            )
            previous = model.policy.action_net.weight.detach().clone()
            model.learn(16)
            self.assertFalse(torch.equal(previous, model.policy.action_net.weight))
            obs = vec.reset()
            tensor = torch.as_tensor(obs)
            dist = model.policy.get_distribution(tensor)
            mask = tensor[:, -len(ACTIONS) :].bool()
            self.assertTrue((dist.distribution.probs[~mask] == 0).all())
            actions, _, logp = model.policy(tensor)
            _, again, _ = model.policy.evaluate_actions(tensor, actions)
            torch.testing.assert_close(logp, again)
            self.assertTrue(torch.isfinite(logp).all())
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.zip"
                model.save(path)
                loaded = cls.load(path, device="cpu")
                np.testing.assert_array_equal(
                    model.predict(obs, deterministic=True)[0],
                    loaded.predict(obs, deterministic=True)[0],
                )
