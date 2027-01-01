import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from journey_gym.device import configure

from .batch import ROOT
from .freeway import HELD, TRAIN, Freeway, verify
from .profile import evaluate


class Traffic(unittest.TestCase):
    def batch(self, *args, **kwargs):
        env = Freeway(*args, **kwargs)
        self.addCleanup(env.close)
        env.reset()
        return env

    def test_reference(self):
        seeds = TRAIN + HELD
        shape = (60, len(seeds))
        for index in (0, 4, 6, 9):
            verify(seeds, np.full(shape, index))
        verify(seeds, np.random.default_rng(42).integers(10, size=shape))

    def test_cut_in(self):
        actions = np.full((60, 2), 4)
        actions[12:, 1] = 9
        verify((77, 77), actions)
        env = self.batch(2, seeds=(77, 77))
        for a in actions[:36]:
            env.step(a)
        speeds = env.snapshot()[:, 16::4]
        self.assertTrue(np.any(speeds[1] < speeds[0] - 1))

    def test_stop_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "traffic.exe"
            subprocess.run(
                [
                    os.environ.get("CC", "gcc"),
                    "-Ibuild/native",
                    "native/traffic_test.c",
                    "-lm",
                    "-o",
                    exe,
                ],
                cwd=ROOT,
                check=True,
            )
            subprocess.run([exe], check=True)

    def test_dispatch(self):
        ref = self.batch(8, simd="scalar")
        others = [self.batch(8)]
        for mode in ("avx2", "avx512"):
            try:
                others.append(self.batch(8, simd=mode))
            except ValueError as exc:
                self.assertIn("unavailable", str(exc))
        for a in np.random.default_rng(31).integers(10, size=(125, 8)):
            ref.step(a)
            for env in others:
                env.step(a)
                for field in ("obs", "rewards", "done", "terms"):
                    np.testing.assert_array_equal(getattr(env, field), getattr(ref, field))
                np.testing.assert_array_equal(ref.snapshot(), env.snapshot())

    def test_independent(self):
        a = self.batch(2, seeds=(1, 12))
        b = self.batch(2, seeds=(12, 1))
        for i in range(65):
            if i == 12:
                a.set_scenario(0, 77)
            a.step([4, 6])
            b.step([6, 4])
            np.testing.assert_array_equal(a.snapshot()[1], b.snapshot()[0])
            if i < 12:
                np.testing.assert_array_equal(a.snapshot()[0], b.snapshot()[1])
        for bad in (-1, 10):
            with self.assertRaises(ValueError):
                a.step([bad, 0])
        with self.assertRaises(ValueError):
            a.set_scenario(0, 23)
        with self.assertRaisesRegex(ValueError, "Freeway-v2"):
            evaluate(object(), None, "auto")

    def test_evaluation_slots(self):
        class Policy:
            scenario_version = "Freeway-v2"

            def predict(self, obs, deterministic):
                return np.array([0, 1, 5, 6]), None

        with tempfile.TemporaryDirectory() as tmp:
            rows = evaluate(Policy(), Path(tmp), "scalar")
            self.assertEqual([r["invalid"] for r in rows], [0] * len(HELD))

    def test_device(self):
        args = SimpleNamespace(device="cuda", threads=1, minibatch=64)
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.set_num_threads"),
            self.assertRaisesRegex(ValueError, "cuda unavailable"),
        ):
            configure(args, 1)
