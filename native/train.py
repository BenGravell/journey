"""Run one matched fixed-scenario CPU benchmark per process."""

import argparse
import ctypes
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from journey_gym.device import configure, options
from journey_gym.env import ACTIONS, JourneyEnv
from journey_gym.spo import SPO
from stable_baselines3 import PPO

from .batch import CONFIG, IDS, Native, Reference
from .freeway import MODES, Freeway
from .profile import evaluate, profile


def peak_mib():
    if sys.platform == "win32":
        # PROCESS_MEMORY_COUNTERS starts with two DWORDs and eight SIZE_T values.
        import ctypes.wintypes as wt

        class Memory(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("faults", wt.DWORD), ("values", ctypes.c_size_t * 8)]

        mem = Memory()
        mem.cb = ctypes.sizeof(mem)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(wt.HANDLE(-1), ctypes.byref(mem), mem.cb):
            raise ctypes.WinError()
        return mem.values[0] / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def record(model):
    # Reconstruct the viewer's full actor checkpoints only after checking every tick.
    batch = Native(1)
    try:
        obs = batch.reset()
        with JourneyEnv(max_steps=CONFIG["maxSteps"]) as world:
            world.reset(options={"leg": 0, "traffic_seed": CONFIG["seed"]})
            for tick in range(CONFIG["maxSteps"]):
                actions, _ = model.predict(obs, deterministic=True)
                obs, r, done, _ = batch.step(actions)
                action = IDS[actions[0]]
                _, reward, terminated, truncated, info = world.step(ACTIONS.index(action))
                if (
                    info["action_id"] != action
                    or bool(done[0]) != (terminated or truncated)
                    or bool(batch.terms[0]) != terminated
                ):
                    raise RuntimeError(f"Replay mismatch at tick {tick + 1}")
                ego = world._obs["ego"]
                np.testing.assert_allclose(
                    batch.snapshot()[0, :5],
                    [ego[k] for k in ("x", "y", "heading", "speed", "station")],
                    rtol=0,
                    atol=1e-6,
                )
                np.testing.assert_allclose(r[0], reward, rtol=0, atol=1e-5)
                if done[0]:
                    log = world.recording()
                    world.replay(log)
                    return log
        raise RuntimeError("Missing episode boundary")
    finally:
        batch.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["native", "js", "freeway"], default="native")
    parser.add_argument("--algo", choices=["ppo", "spo"], default="ppo")
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--steps", type=int, default=8192)
    parser.add_argument("--out", type=Path, required=True)
    options(parser, batch=None)
    parser.set_defaults(threads=None)
    parser.add_argument("--simd", choices=MODES, default="auto", help="Freeway traffic kernel")
    args = parser.parse_args()
    if args.backend != "freeway" and args.simd != "auto":
        parser.error("--simd applies to --backend freeway")
    if args.steps < 1 or args.worlds < 1:
        parser.error("Counts must be positive")
    if args.threads is None:
        args.threads = 4 if args.backend == "freeway" else 1
    if args.minibatch is None:
        # A power of two that divides the rollout, even for odd batch widths.
        args.minibatch = (
            min(1024, 64 * (args.worlds & -args.worlds)) if args.backend == "freeway" else 64
        )
    try:
        device = configure(args, args.worlds)
        env = (
            Freeway(args.worlds, simd=args.simd)
            if args.backend == "freeway"
            else (Native if args.backend == "native" else Reference)(args.worlds)
        )
    except ValueError as exc:
        parser.error(str(exc))
    try:
        args.out.mkdir(parents=True, exist_ok=False)
        model = (PPO if args.algo == "ppo" else SPO)(
            "MlpPolicy",
            env,
            seed=23,
            n_steps=64,
            batch_size=args.minibatch,
            n_epochs=4,
            device=device,
        )
        if args.backend == "freeway":
            result = profile(model, env, args, peak_mib)
            model.save(args.out / "model.zip")
            result["evaluation"] = evaluate(
                type(model).load(args.out / "model.zip", device=device), args.out, args.simd
            )
            print(json.dumps(result, indent=2))
            (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
            return
        start = perf_counter()
        model.learn(args.steps)
        duration = perf_counter() - start
        result = dict(
            backend=args.backend,
            threads=args.threads,
            minibatch=args.minibatch,
            device=str(device),
            algorithm=args.algo,
            worlds=args.worlds,
            steps=model.num_timesteps,
            seconds=duration,
            training_sps=model.num_timesteps / duration,
            python_peak_mib=peak_mib(),
        )
        if args.backend == "js":
            env.bridge.batch([], profile=True)
            result["node_peak_mib"] = env.bridge.last_profile["peakKiB"] / 1024
        model.save(args.out / "model.zip")
        if args.backend == "native":
            log = record(model)
            (args.out / "episode.json").write_text(json.dumps(log))
            result["outcome"] = log["checkpoints"][-1]["reason"]
    finally:
        env.close()
    print(json.dumps(result, indent=2))
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
