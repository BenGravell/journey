"""Freeway-v2 observations, scenario split and reference comparisons."""

import ctypes as ct
from math import cos, sin

import numpy as np
from journey_gym.bridge import Bridge
from journey_gym.env import rewards

from .batch import LIB, Native

TRAIN = (1, 12, 20, 30, 32, 33, 50, 51)
HELD = (72, 77, 80, 123)
MODES = {"auto": 0, "scalar": 1, "avx2": 2, "avx512": 512}
IDS = tuple(f"a:{lane}:{a}" for lane in (0, -2) for a in range(-1, 4))
VERSION = "Freeway-v2"
HORIZON = 60


class Freeway(Native):
    features = 28
    ids = IDS
    columns = 45
    library = LIB.with_name("freeway" + LIB.suffix)

    def __init__(self, n, *, simd="auto", seeds=None):
        super().__init__(n)
        try:
            self.mode = MODES[simd]
            self.lib.journey_mode.argtypes = [ct.c_int]
            code = self.lib.journey_mode(self.mode)
            if code < 0:
                raise ValueError(f"{simd} unavailable with this compiler or processor")
            self.simd = next(key for key, val in MODES.items() if val == code)
            self.lib.journey_seed.argtypes = [ct.c_void_p] + [ct.c_int] * 4
            if seeds is not None and len(seeds) != n:
                raise ValueError("Provide one traffic seed per slot")
            for i in range(n):
                self.set_scenario(
                    i, TRAIN[i % len(TRAIN)] if seeds is None else seeds[i], fixed=seeds is not None
                )
        except BaseException:
            self.close()
            raise

    def set_scenario(self, i, seed, *, fixed=True):
        if (
            not self.handle
            or not 0 <= i < self.num_envs
            or seed not in (TRAIN + HELD if fixed else TRAIN)
        ):
            raise ValueError("Invalid freeway slot or traffic seed")
        if not self.lib.journey_seed(self.handle, i, int(seed), fixed, self.mode):
            raise ValueError("Rebuild native library to load traffic seeds")


def encode(state):
    ego = state["ego"]
    c, s = cos(ego["heading"]), sin(ego["heading"])
    out = [ego["speed"] / 40, ego["station"] / 160, ego["lateral"] / 5, state["tick"] / 60]
    for car in state["actors"]:
        x, y = car["x"] - ego["x"], car["y"] - ego["y"]
        out.extend([(x * c + y * s) / 320, (y * c - x * s) / 64, car["speed"] / 40])
    return out


def verify(seeds, actions, *, record=False):
    """Check a full batch against live JS up to each world's first terminal tick."""
    n = len(seeds)
    env = Freeway(n, seeds=seeds)
    bridge = Bridge(IDS)
    try:
        replies = bridge.batch(
            [
                dict(slot=i, op="reset", config=dict(leg=0, seed=seed, maxSteps=HORIZON))
                for i, seed in enumerate(seeds)
            ]
        )
        states = [r["observation"] for r in replies]
        active = list(range(n))
        np.testing.assert_allclose(env.reset(), [encode(s) for s in states], atol=1e-6, rtol=0)
        if not all(all(r["mask"]) for r in replies):
            raise ValueError("Invalid initial mask")
        for indices in actions:
            if not active:
                break
            replies = bridge.batch([dict(slot=i, op="step", id=IDS[indices[i]]) for i in active])
            obs, r, done, _ = env.step(indices)
            snapshots = env.snapshot()
            for i, reply in zip(active.copy(), replies, strict=True):
                o = reply["observation"]
                e = o["ego"]
                agents = o["actors"]
                terms = rewards(states[i], o, False)
                label = f"seed {seeds[i]}, tick {o['tick']}"
                if (
                    [a["id"] for a in agents] != list(range(8))
                    or reply["mask"] != [not done[i]] * len(IDS)
                    or reply["action"] != IDS[indices[i]]
                    or bool(env.terms[i]) != reply["terminated"]
                    or bool(done[i]) != (reply["terminated"] or reply["truncated"])
                    or o["collisions"] != ["traffic"] * int(snapshots[i, 7]).bit_count()
                ):
                    raise ValueError(
                        f"{label}: events, identity or mask differ: {reply['mask']}, {o['collisions']}"
                    )
                expected = [e[k] for k in ("x", "y", "heading", "speed", "station", "lateral")] + [
                    o["tick"],
                    snapshots[i, 7],
                    indices[i],
                ]
                expected.extend(terms[k] for k in ("progress", "overspeed", "comfort", "collision"))
                expected.extend(a[k] for a in agents for k in ("x", "y", "heading", "speed"))
                np.testing.assert_allclose(snapshots[i], expected, atol=1e-6, rtol=0, err_msg=label)
                np.testing.assert_allclose(r[i], sum(terms.values()), atol=1e-5, rtol=0)
                np.testing.assert_allclose(
                    env.final[i] if done[i] else obs[i], encode(o), atol=1e-6, rtol=0
                )
                if done[i]:
                    active.remove(i)
                states[i] = o
        if active:
            raise ValueError("Missing terminal tick")
        if record:
            logs = bridge.batch([dict(slot=i, op="record") for i in range(n)])
            bridge.batch([dict(slot=i, op="replay", log=log) for i, log in enumerate(logs)])
            return logs
    finally:
        bridge.close()
        env.close()
