"""Single-ego driving task using Journey's original simulator."""

import math
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .bridge import Bridge

ACTIONS = (
    "brake",
    "a:0:-3",
    "a:0:-1",
    "a:0:0",
    "a:0:1",
    "a:0:2",
    "a:0:3",
    "a:-2:0",
    "a:-2:1",
    "a:-4:0",
    "q:0:0:p4:0.14",
    "q:-2:0:p4:0.14",
)
COAST = ACTIONS.index("a:0:0")
NEIGHBORS = 8
SIZE = 6 + 5 * 6 + NEIGHBORS * 7 + len(ACTIONS)


def encode(obs, mask):
    ego = obs["ego"]
    c, s = math.cos(ego["heading"]), math.sin(ego["heading"])

    def relative(point):
        x, y = point["x"] - ego["x"], point["y"] - ego["y"]
        angle = point["heading"] - ego["heading"]
        return [(c * x + s * y) / 100, (c * y - s * x) / 30, math.cos(angle), math.sin(angle)]

    features = [
        ego["speed"] / 35,
        ego["lateral"] / 10,
        ego["longitudinalAcceleration"] / 6,
        ego["lateralAcceleration"] / 6,
        obs["speedLimit"] / 35,
        obs["remaining"] / 5500,
    ]
    for point in obs["route"]:
        features.extend([*relative(point), point["lanes"] / 5, point["speedLimit"] / 35])

    def distance(actor):
        return ((actor["x"] - ego["x"]) ** 2 + (actor["y"] - ego["y"]) ** 2, str(actor["id"]))

    actors = sorted(obs["actors"], key=distance)[:NEIGHBORS]
    for actor in actors:
        features.extend(
            [1, actor["kind"] == "pedestrian", *relative(actor), actor.get("speed", 0) / 35]
        )
    features.extend([0] * (7 * (NEIGHBORS - len(actors))))
    return np.clip(np.asarray(features + mask, dtype=np.float32), -1, 1)


def rewards(before, after, invalid):
    ego = after["ego"]
    return {
        "progress": (ego["station"] - before["ego"]["station"]) / 2,
        "overspeed": -0.10 * max(0, ego["speed"] - after["speedLimit"]),
        "comfort": -0.005
        * (ego["longitudinalAcceleration"] ** 2 + ego["lateralAcceleration"] ** 2),
        "invalid": -0.5 * invalid,
        "arrival": 100.0 * (after["reason"] == "arrival"),
        "collision": -100.0 * (after["reason"] == "collision"),
    }


class JourneyEnv(gym.Env):
    metadata: ClassVar[dict] = {"render_modes": []}

    def __init__(self, *, legs=(0,), max_steps=10000, bridge=None, slot=0):
        self.legs = tuple(legs)
        if not self.legs or any(type(i) is not int or not 0 <= i < 12 for i in self.legs):
            raise ValueError("legs must contain Stockholm indices from 0 to 11")
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        self.max_steps = max_steps
        self.slot = slot
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(-1, 1, shape=(SIZE,), dtype=np.float32)
        self._own = bridge is None
        self._bridge = bridge
        self._obs = None

    def _call(self, op, **args):
        if self._bridge is None:
            self._bridge = Bridge(ACTIONS)
        return self._bridge.batch([dict(slot=self.slot, op=op, **args)])[0]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opts = options or {}
        if set(opts) - {"leg", "traffic_seed"}:
            raise ValueError("Unknown reset option")
        leg = opts.get("leg", int(self.np_random.choice(self.legs)))
        traffic_seed = opts.get("traffic_seed", int(self.np_random.integers(2**32)))
        self._config = {"leg": leg, "seed": traffic_seed, "maxSteps": self.max_steps}
        reply = self._call("reset", config=self._config)
        self._obs, self._mask = reply["observation"], reply["mask"]
        self._start = self._obs["ego"]["station"]
        return encode(self._obs, self._mask), self._info()

    def _info(self):
        return {
            "leg": self._config["leg"],
            "traffic_seed": self._config["seed"],
            "action_mask": self.action_masks(),
            "reason": self._obs["reason"],
            "collisions": list(self._obs["collisions"]),
            "seconds": self._obs["time"],
            "distance_m": self._obs["ego"]["station"] - self._start,
        }

    def action_masks(self):
        if self._obs is None:
            raise gym.error.ResetNeeded()
        return np.asarray(self._mask, dtype=bool)

    def _command(self, action):
        if self._obs is None or self._obs["reason"]:
            raise gym.error.ResetNeeded("Call reset before stepping")
        if not self.action_space.contains(action):
            raise ValueError("Action outside discrete space")
        index = int(action)
        if not self._mask[index]:
            index = COAST if self._mask[COAST] else 0
        return {"op": "step", "slot": self.slot, "id": ACTIONS[index]}

    def _accept(self, reply, requested):
        invalid = requested != "expert" and requested != reply["action"]
        obs = reply["observation"]
        terms = rewards(self._obs, obs, invalid)
        self._obs, self._mask = obs, reply["mask"]
        info = self._info()
        info.update(
            action_id=reply["action"],
            invalid_action=invalid,
            rewards=terms,
            acceleration=math.hypot(
                obs["ego"]["longitudinalAcceleration"], obs["ego"]["lateralAcceleration"]
            ),
        )
        return (
            encode(obs, self._mask),
            sum(terms.values()),
            reply["terminated"],
            reply["truncated"],
            info,
        )

    def step(self, action):
        command = self._command(action)
        return self._accept(self._bridge.batch([command])[0], ACTIONS[int(action)])

    def step_expert(self):
        self._command(0)
        return self._accept(self._call("step", id="expert"), "expert")

    def recording(self):
        if self._obs is None:
            raise gym.error.ResetNeeded()
        return self._call("record")

    def replay(self, log):
        return self._call("replay", log=log)

    def close(self):
        if self._own and self._bridge is not None:
            self._bridge.close()
            self._bridge = None
        self._obs = None
