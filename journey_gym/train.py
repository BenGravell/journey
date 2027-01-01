"""Train a continuous Stable Baselines policy."""

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from . import JourneyEnv, device
from .spo import SPO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=["ppo", "spo"], default="ppo")
    parser.add_argument("--steps", type=int, default=65536)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--out", type=Path, required=True)
    device.options(parser)
    args = parser.parse_args()
    if min(args.steps, args.worlds) < 1:
        parser.error("Use positive steps and worlds")
    backend = device.configure(args, args.worlds)
    env = DummyVecEnv([JourneyEnv] * args.worlds)
    try:
        cls = PPO if args.algo == "ppo" else SPO
        model = cls(
            "MlpPolicy",
            env,
            seed=args.seed,
            device=backend,
            n_steps=64,
            batch_size=args.minibatch,
            verbose=1,
        )
        model.learn(args.steps)
        model.save(args.out)
    finally:
        env.close()


if __name__ == "__main__":
    main()
