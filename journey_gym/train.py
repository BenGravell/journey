"""Train and compare PPO and SPO on matched Stockholm scenarios."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import stable_baselines3 as sb3
import torch
from stable_baselines3.common.vec_env import VecMonitor

from .device import configure, options
from .env import COAST, JourneyEnv
from .policy import JourneyPolicy
from .spo import SPO
from .vector import JourneyVecEnv

MODELS = {"ppo": sb3.PPO, "spo": SPO}
TRAIN_LEGS = (0, 2, 4, 6, 8, 10)
EVAL_LEGS = (1, 3, 5, 7, 9, 11)


def evaluate(env, name, model, args):
    rows = []
    for i in range(args.episodes):
        leg = EVAL_LEGS[i % len(EVAL_LEGS)]
        obs, _ = env.reset(options={"leg": leg, "traffic_seed": args.eval_seed + i})
        total = squared = invalid = 0
        while True:
            if name == "expert":
                result = env.step_expert()
            else:
                action = (
                    COAST
                    if model is None
                    else int(model.predict(obs, deterministic=True)[0].item())
                )
                result = env.step(action)
            obs, reward, terminated, truncated, info = result
            total += reward
            invalid += int(info["invalid_action"])
            squared += info["acceleration"] ** 2
            if terminated or truncated:
                break
        log = env.recording()
        (args.out / f"{name}-{i}.json").write_text(json.dumps(log), encoding="utf-8")
        rows.append(
            {
                "policy": name,
                "leg": leg,
                "traffic_seed": info["traffic_seed"],
                "reward": total,
                "reason": info["reason"],
                "contacts": info["collisions"],
                "distance_m": info["distance_m"],
                "seconds": info["seconds"],
                "rms_acceleration": math.sqrt(squared / len(log["actions"])),
                "invalid_actions": invalid,
                "steps": len(log["actions"]),
            }
        )
    print(
        name,
        "mean return",
        round(sum(r["reward"] for r in rows) / len(rows), 2),
        "arrivals",
        sum(r["reason"] == "arrival" for r in rows),
        "collisions",
        sum(r["reason"] == "collision" for r in rows),
        flush=True,
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=["ppo", "spo", "both"], default="both")
    parser.add_argument(
        "--steps", type=int, default=4096, help="per learner, rounded up to full rollouts"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=256)
    parser.add_argument("--eval-horizon", type=int, default=512)
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--eval-seed", type=int, default=100000)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--out", type=Path, required=True, help="new run directory")
    parser.add_argument("--expert", action="store_true", help="also score the original planner")
    parser.add_argument(
        "--evaluate-only", action="store_true", help="load existing models from --out"
    )
    options(parser)
    args = parser.parse_args()
    if min(args.steps, args.envs, args.episodes, args.horizon, args.eval_horizon) < 1:
        parser.error("Counts must be positive")
    if not 1 <= args.workers <= args.envs:
        parser.error("Choose between one worker and one per environment")
    if not 0 < args.epsilon < 1:
        parser.error("epsilon must be in (0, 1)")
    try:
        device = configure(args, args.envs)
    except ValueError as exc:
        parser.error(str(exc))
    if args.evaluate_only:
        if not args.out.is_dir():
            parser.error("Missing model directory")
        models = args.out
        args.out = models / f"eval-{args.eval_seed}-{args.eval_horizon}"
    else:
        models = args.out
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "settings": {**vars(args), "out": str(args.out)},
        "sb3": sb3.__version__,
        "policy": "masked",
        "torch": torch.__version__,
        "training": {},
        "evaluation": [],
    }
    with JourneyEnv(max_steps=args.eval_horizon) as env:
        report["evaluation"].extend(evaluate(env, "coast", None, args))
        if args.expert:
            report["evaluation"].extend(evaluate(env, "expert", None, args))
        for name, cls in MODELS.items():
            if args.algo not in (name, "both"):
                continue
            path = models / (name + ".zip")
            if not args.evaluate_only:
                train = VecMonitor(
                    JourneyVecEnv(
                        args.envs, workers=args.workers, legs=TRAIN_LEGS, max_steps=args.horizon
                    )
                )
                try:
                    model = cls(
                        JourneyPolicy,
                        train,
                        n_steps=64,
                        batch_size=args.minibatch,
                        n_epochs=4,
                        clip_range=args.epsilon,
                        learning_rate=3e-4,
                        seed=args.seed,
                        device=device,
                    )
                    start = perf_counter()
                    model.learn(total_timesteps=args.steps)
                    elapsed = perf_counter() - start
                    model.save(path)
                    report["training"][name] = {"steps": model.num_timesteps, "seconds": elapsed}
                    print(name, model.num_timesteps, "steps in", round(elapsed, 2), "s", flush=True)
                finally:
                    train.close()
            loaded = cls.load(path, device=device)
            report["evaluation"].extend(evaluate(env, name, loaded, args))
    (args.out / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
