"""Run a repeatable CPU sweep. Use native.train separately for policy evaluation."""

import json
from argparse import ArgumentParser
from statistics import median
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO

from .freeway import MODES, Freeway
from .profile import learn


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Invalid repeat count")
    result = {"simulation": [], "ppo": []}
    for mode in list(MODES)[1:]:
        try:
            env = Freeway(128, simd=mode)
        except ValueError:
            continue
        try:
            env.reset()
            indices = np.random.default_rng(42).integers(10, size=(256, 128))
            times = []
            for _ in range(args.repeats + 1):
                start = perf_counter()
                for row in indices:
                    env.actions[:] = row
                    env.advance()
                times.append(perf_counter() - start)
            result["simulation"].append(dict(mode=env.simd, sps=indices.size / median(times[1:])))
        finally:
            env.close()
    env = Freeway(128)
    try:
        # Warm up PyTorch before measuring identical rollouts.
        for threads, batch in [
            (1, 256),
            (1, 64),
            (1, 256),
            (1, 512),
            (1, 1024),
            (2, 512),
            (4, 512),
            (2, 1024),
            (4, 1024),
        ]:
            torch.set_num_threads(threads)
            times = []
            for _ in range(args.repeats):
                model = PPO(
                    "MlpPolicy",
                    env,
                    seed=23,
                    n_steps=64,
                    batch_size=batch,
                    n_epochs=4,
                    device="cpu",
                )
                times.append(learn(model, 8192)[0])
            result["ppo"].append(dict(threads=threads, minibatch=batch, sps=8192 / median(times)))
        result["ppo"].pop(0)
    finally:
        env.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
