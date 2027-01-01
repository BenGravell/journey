"""Native PufferLib buffers and a matched JS reference task for SB3."""

import ctypes as ct
import math
import sys
from pathlib import Path

import numpy as np
from gymnasium import spaces
from journey_gym.bridge import Bridge
from journey_gym.env import rewards
from stable_baselines3.common.vec_env import VecEnv

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "build/native" / ("journey.dll" if sys.platform == "win32" else "journey.so")
IDS = tuple(f"a:0:{a}" for a in (-3, -1, 0, 1, 2, 3))
CONFIG = dict(leg=0, seed=23, maxSteps=50)


def encode(state):
    ego = state["ego"]
    lead = next(car for car in state["actors"] if car["id"] == 0)
    gap = (lead["x"] - ego["x"]) * math.cos(ego["heading"]) + (lead["y"] - ego["y"]) * math.sin(
        ego["heading"]
    )
    return [
        ego["speed"] / 35,
        ego["station"] / 125,
        gap / 100,
        lead["speed"] / 35,
        state["tick"] / 50,
    ]


class Batch(VecEnv):
    render_mode = None
    features = 5
    ids = IDS

    def __init__(self, n):
        if not 1 <= n <= 1_000_000:
            raise ValueError("Invalid batch size")
        super().__init__(
            n, spaces.Box(-1, 1, (self.features,), np.float32), spaces.Discrete(len(self.ids))
        )
        self.obs = np.empty((n, self.features), np.float32)
        self.final = np.empty_like(self.obs)
        self.actions = np.empty(n, np.float32)
        self.rewards = np.empty(n, np.float32)
        self.done = np.empty(n, bool)
        self.terms = np.empty(n, np.float32)
        self.ready = False

    def step_async(self, actions):
        if not self.ready:
            raise RuntimeError("Reset before stepping")
        actions = np.asarray(actions)
        if (
            actions.shape != (self.num_envs,)
            or actions.dtype.kind not in "iu"
            or np.any((actions < 0) | (actions >= len(self.ids)))
        ):
            raise ValueError("Expected one legal acceleration index per world")
        self.actions[:] = actions

    def step_wait(self):
        self.advance()
        infos = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(self.done):
            infos[i] = {
                "terminal_observation": self.final[i].copy(),
                "TimeLimit.truncated": not bool(self.terms[i]),
            }
        return self.obs.copy(), self.rewards.copy(), self.done.copy(), infos

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError("Fixed scenario")

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError("Batch operations only")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]


class Native(Batch):
    library = LIB
    columns = 6

    def __init__(self, n):
        super().__init__(n)
        lib = self.lib = ct.CDLL(str(self.library))
        ptr = ct.c_void_p
        lib.journey_create.argtypes = [ct.c_int, ptr, ptr, ptr, ptr]
        lib.journey_create.restype = ptr
        for name, extra in (("reset", 0), ("step", 2), ("snapshot", 1), ("free", 0)):
            fn = getattr(lib, "journey_" + name)
            fn.argtypes = [ptr, ct.c_int] + [ptr] * extra
            fn.restype = None
        self.handle = lib.journey_create(
            n,
            self.obs.ctypes.data,
            self.actions.ctypes.data,
            self.rewards.ctypes.data,
            self.terms.ctypes.data,
        )
        if not self.handle:
            raise MemoryError()

    def reset(self):
        if not self.handle:
            raise RuntimeError("Closed")
        self.lib.journey_reset(self.handle, self.num_envs)
        self.actions.fill(2)
        self.ready = True
        return self.obs.copy()

    def advance(self):
        if not self.ready:
            raise RuntimeError("Reset before stepping")
        self.lib.journey_step(
            self.handle, self.num_envs, self.final.ctypes.data, self.done.ctypes.data
        )

    def snapshot(self):
        if not self.ready:
            raise RuntimeError("Reset before stepping")
        data = np.empty((self.num_envs, self.columns), np.float64)
        self.lib.journey_snapshot(self.handle, self.num_envs, data.ctypes.data)
        return data

    def close(self):
        if self.handle:
            self.lib.journey_free(self.handle, self.num_envs)
            self.handle = None
            self.ready = False


class Reference(Batch):
    def __init__(self, n):
        super().__init__(n)
        self.bridge = Bridge(IDS)
        self.states = [None] * n
        self.last = [None] * n

    def _reset(self, slots):
        commands = [dict(slot=int(i), op="reset", config=CONFIG) for i in slots]
        for i, reply in zip(slots, self.bridge.batch(commands), strict=True):
            self.states[i] = reply["observation"]
            self.obs[i] = encode(self.states[i])
            if not all(reply["mask"]):
                raise ValueError("Unavailable action at reset")

    def reset(self):
        self._reset(range(self.num_envs))
        self.ready = True
        return self.obs.copy()

    def advance(self):
        commands = [dict(slot=i, op="step", id=IDS[int(a)]) for i, a in enumerate(self.actions)]
        for i, reply in enumerate(self.bridge.batch(commands)):
            state = self.last[i] = reply["observation"]
            self.rewards[i] = sum(rewards(self.states[i], state, False).values())
            self.states[i] = state
            self.terms[i] = reply["terminated"]
            self.done[i] = reply["terminated"] or reply["truncated"]
            if reply["action"] != commands[i]["id"] or (
                not self.done[i] and not all(reply["mask"])
            ):
                raise ValueError("Action or mask divergence")
            self.obs[i] = encode(state)
            if self.done[i]:
                self.final[i] = self.obs[i]
        if self.done.any():
            self._reset(np.flatnonzero(self.done))

    def close(self):
        self.bridge.close()
        self.ready = False
