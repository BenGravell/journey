"""Freeway-v2 benchmarking and held-out evaluation."""

import json
from time import perf_counter

import numpy as np
import torch

from .freeway import HELD, HORIZON, IDS, VERSION, Freeway, verify


def learn(model, steps):
    # Profile training only. Avoid synchronizing the device in the rollout loop.
    env = model.get_env()
    timers = dict(inference=0.0, updates=0.0, env=0.0, simulation=0.0)

    def timed(fn, key):
        def call(*args, **kwargs):
            start = perf_counter()
            result = fn(*args, **kwargs)
            timers[key] += perf_counter() - start
            return result

        return call

    targets = [
        (model, "train", "updates"),
        (model.policy, "forward", "inference"),
        (env, "step", "env"),
        (env, "advance", "simulation"),
    ]
    for obj, name, key in targets:
        setattr(obj, name, timed(getattr(obj, name), key))
    try:
        start = perf_counter()
        model.learn(steps)
        seconds = perf_counter() - start
    finally:
        for obj, name, _ in targets:
            delattr(obj, name)
    timers["buffers"] = timers.pop("env") - timers["simulation"]
    timers["other"] = seconds - sum(timers.values())
    return seconds, timers


def evaluate(model, out, simd):
    if getattr(model, "scenario_version", None) != VERSION:
        raise ValueError("Expected a Freeway-v2 checkpoint")
    env = Freeway(len(HELD), seeds=HELD, simd=simd)
    actions = []
    rows = []
    try:
        obs = env.reset()
        active = np.ones(len(HELD), bool)
        cost = np.zeros(len(HELD))
        returns = np.zeros(len(HELD))
        for tick in range(1, HORIZON + 1):
            a, _ = model.predict(obs, deterministic=True)
            actions.append(a.copy())
            obs, r, done, _ = env.step(a)
            state = env.snapshot()
            returns += r
            cost += state[:, 11] / -0.005
            for i in np.flatnonzero(active & done):
                rows.append(
                    dict(
                        seed=HELD[i],
                        contacts=int(state[i, 7]).bit_count(),
                        distance_m=state[i, 4],
                        rms_acceleration=np.sqrt(cost[i] / tick),
                        ticks=tick,
                        reason="collision" if env.terms[i] else "time-limit",
                        reward=returns[i],
                    )
                )
            active &= ~done
            if not active.any():
                break
        logs = verify(HELD, actions, record=True)
        for i, (seed, log) in enumerate(zip(HELD, logs, strict=True)):
            row = next(row for row in rows if row["seed"] == seed)
            row["invalid"] = sum(
                IDS[a[i]] != actual
                for a, actual in zip(actions[: row["ticks"]], log["actions"], strict=True)
            )
            (out / f"episode-{seed}.json").write_text(json.dumps(log) + "\n")
        return sorted(rows, key=lambda row: row["seed"])
    finally:
        env.close()


def profile(model, env, args, peak):
    model.scenario_version = VERSION
    seconds, parts = learn(model, args.steps)
    result = dict(
        task=VERSION,
        algorithm=args.algo,
        worlds=args.worlds,
        steps=model.num_timesteps,
        seconds=seconds,
        training_sps=model.num_timesteps / seconds,
        python_peak_mib=peak(),
        simd=env.simd,
        torch_cpu=torch.backends.cpu.get_cpu_capability(),
        device=str(model.device),
        threads=args.threads,
        minibatch=args.minibatch,
        timing=parts,
        gradient_steps=model.num_timesteps * model.n_epochs // args.minibatch,
    )
    return result
