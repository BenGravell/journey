"""Check the C transition against live JS and the frozen collision trace."""

import json
import unittest

import numpy as np

from .batch import IDS, ROOT, Native, Reference


class TestBatch(unittest.TestCase):
    def test_transitions(self):
        frozen = json.loads((ROOT / "tests/stockholm-traces.json").read_text())["collision"]
        n = 10
        js = Reference(n)
        self.addCleanup(js.close)
        native = Native(n)
        self.addCleanup(native.close)
        np.testing.assert_allclose(native.reset(), js.reset(), atol=1e-6, rtol=0)
        rng = np.random.default_rng(42)
        for t in range(100):
            actions = np.r_[np.arange(6), rng.integers(6, size=n - 6)]
            a = native.step(actions)
            b = js.step(actions)
            np.testing.assert_allclose(a[0], b[0], atol=1e-6, rtol=0)
            np.testing.assert_allclose(a[1], b[1], atol=1e-5, rtol=0)
            np.testing.assert_array_equal(a[2], b[2])
            np.testing.assert_array_equal(native.terms, js.terms)
            states = native.snapshot()
            for i, state in enumerate(js.last):
                ego = state["ego"]
                expected = [ego[k] for k in ("x", "y", "heading", "speed", "station")] + [
                    state["tick"]
                ]
                np.testing.assert_allclose(states[i], expected, atol=1e-6, rtol=0)
                self.assertEqual(state["collisions"], ["traffic"] if native.terms[i] else [])
                if a[2][i]:
                    self.assertEqual(a[3][i]["TimeLimit.truncated"], b[3][i]["TimeLimit.truncated"])
                    np.testing.assert_allclose(native.final[i], js.final[i], atol=1e-6, rtol=0)
            action, event, contacts, *pose = frozen[t % 50 + 1]
            self.assertEqual(action, IDS[actions[5]])
            self.assertEqual(event, js.last[5]["reason"])
            self.assertEqual(contacts, js.last[5]["collisions"])
            np.testing.assert_allclose(states[5, :4], pose, atol=1e-6, rtol=0)
        with self.assertRaises(ValueError):
            native.step(np.full(n, 6))
        native.close()
        with self.assertRaises(RuntimeError):
            native.reset()
