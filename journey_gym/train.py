"""Train a continuous Stable Baselines policy."""

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from . import JourneyEnv, device
from .spo import SPO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=["ppo", "spo"], default="ppo")
    parser.add_argument("--steps", type=int, default=65536)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument(
        "--parallel", action="store_true", help="Run each world in its own CPU process"
    )
    parser.add_argument(
        "--rollout-steps", type=int, default=64, help="Steps per world between policy updates"
    )
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--out", type=Path, required=True)
    device.options(parser)
    args = parser.parse_args()
    if min(args.steps, args.worlds, args.rollout_steps) < 1:
        parser.error("Use positive steps, worlds and rollout steps")
    if not 0 <= args.seed <= 2**32 - args.worlds:
        parser.error("Each world needs a valid unsigned 32-bit seed")
    backend = device.configure(args, args.worlds, args.rollout_steps)
    vector_env = SubprocVecEnv if args.parallel else DummyVecEnv
    env = vector_env([JourneyEnv] * args.worlds)
    try:
        cls = PPO if args.algo == "ppo" else SPO
        model = cls(
            "MlpPolicy",
            env,
            seed=args.seed,
            device=backend,
            n_steps=args.rollout_steps,
            batch_size=args.minibatch,
            verbose=1,
        )
        model.learn(args.steps)
        model.save(args.out)
    finally:
        env.close()


if __name__ == "__main__":
    main()
