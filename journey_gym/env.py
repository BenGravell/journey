"""Gymnasium bindings for the same C planner used by RLtools."""

import ctypes as ct
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import gymnasium as gym
import numpy as np

TASK = "Journey-v0"
ROOT = Path(
    os.environ.get("JOURNEY_NATIVE_DIR", Path(__file__).resolve().parents[1] / "build/native")
)
REASONS = ("running", "collision", "arrival", "timeout")


@lru_cache
def atlas():
    meta = json.loads((ROOT / "stockholm.json").read_text())
    raw = (ROOT / "stockholm.bin").read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["hash"]:
        raise ValueError("Graph hash mismatch")
    return meta, np.frombuffer(raw, np.float64)


@lru_cache
def library():
    atlas()
    lib = ct.CDLL(str(ROOT / ("frenet.dll" if os.name == "nt" else "frenet.so")))
    p, i, u = ct.c_void_p, ct.c_int, ct.c_uint
    for name, result, args in [
        ("load", i, [ct.c_char_p]),
        ("new", p, [u]),
        ("free", None, [p]),
        ("reset", i, [p, i, u, p]),
        ("route", i, [p, p, i, u, i, i, p]),
        ("start", i, [p]),
        ("seed", u, [p]),
        ("frame", None, [p, p]),
        ("step", ct.c_float, [p, p, p, p]),
    ]:
        fn = getattr(lib, "fr_" + name)
        fn.argtypes = args
        fn.restype = result
    if not lib.fr_load(os.fsencode(ROOT / "stockholm.bin")):
        raise RuntimeError("Rebuild the Stockholm simulator with python -m native.build")
    return lib


class JourneyEnv(gym.Env):
    """Use record=True to keep complete frames for deterministic replay."""

    def __init__(self, record=False):
        self.action_space = gym.spaces.Box(-1, 1, (10,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (200,), np.float32)
        self.lib = library()
        self.world = None
        self.done = True
        self.record = record
        self.frame = np.empty(56, np.float64)

    def close(self):
        if self.world:
            self.lib.fr_free(self.world)
            self.world = None
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opts = options or {}
        route = opts.get("route")
        traffic = opts.get(
            "traffic_seed", seed if seed is not None else int(self.np_random.integers(2**32))
        )
        if not isinstance(traffic, int) or not 0 <= traffic < 2**32:
            raise ValueError("Expected uint32 traffic_seed")
        self.close()
        self.world = self.lib.fr_new(traffic)
        if not self.world:
            raise MemoryError()
        obs = np.empty(200, np.float32)
        extra = {}
        n = atlas()[0]["edges"]
        if route is None:
            start = opts.get("start", -1)
            if (
                not isinstance(start, int)
                or not -1 <= start < n
                or "vehicle" in opts
                or "horizon" in opts
            ):
                raise ValueError("Invalid start or missing route")
            ok = self.lib.fr_reset(self.world, start, traffic, obs.ctypes.data)
        else:
            horizon = opts.get("horizon", 600)
            vehicle = opts.get("vehicle", "car")
            if (
                not 1 <= len(route) <= 2048
                or any(not isinstance(i, int) or not 0 <= i < n for i in route)
                or vehicle not in ("car", "van")
                or not isinstance(horizon, int)
                or not 1 <= horizon <= 36000
            ):
                raise ValueError("Invalid itinerary")
            ids = np.array(route, dtype=np.int32)
            ok = self.lib.fr_route(
                self.world,
                ids.ctypes.data,
                len(ids),
                traffic,
                horizon,
                vehicle == "van",
                obs.ctypes.data,
            )
            extra = dict(route=list(route), vehicle=vehicle, horizon=horizon)
        if not ok:
            raise ValueError("Invalid route or turn")
        config = dict(
            start=self.lib.fr_start(self.world), seed=self.lib.fr_seed(self.world), **extra
        )
        self.log = dict(
            format=2, task=TASK, graph=atlas()[0]["hash"], config=config, actions=[], frames=[]
        )
        self.done = False
        return obs, config.copy()

    def step(self, action):
        if self.done:
            raise gym.error.ResetNeeded("Call reset before stepping")
        a = np.ascontiguousarray(action, dtype=np.float32)
        if not self.action_space.contains(a):
            raise ValueError("Expected ten actions in [-1,1]")
        obs = np.empty(200, np.float32)
        reason = ct.c_int()
        reward = self.lib.fr_step(self.world, a.ctypes.data, obs.ctypes.data, ct.byref(reason))
        self.lib.fr_frame(self.world, self.frame.ctypes.data)
        code = reason.value
        self.done = bool(code)
        if self.record:
            self.log["actions"].append(a.tolist())
            self.log["frames"].append(self.frame.tolist())
        info = dict(
            reason=REASONS[code],
            progress=float(self.frame[2]),
            edge=int(self.frame[7]),
            contact=int(self.frame[9]),
            adjusted=bool(self.frame[11]),
        )
        return obs, reward, code in (1, 2), code == 3, info

    def recording(self):
        if not self.record or not self.done or not self.world:
            raise RuntimeError("Finish an episode with record=True first")
        return self.log
