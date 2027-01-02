"""Train horizon curricula and stall-cost configurations, then compare on matched cases."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from .rltools import EXE, OUT, ROOT, ROLLOUT, ensure_built


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=65536)
    p.add_argument("--train-seeds", type=int, nargs="+", default=[23, 24])
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[1001, 2001, 3001])
    p.add_argument("--horizons", type=int, nargs="+", default=[200, 600])
    p.add_argument("--stall-costs", type=float, nargs="+", default=[0.0, 0.15])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--rl-tools", type=Path, default=ROOT / "build/rl-tools")
    args = p.parse_args()
    if (
        args.steps <= 0
        or args.steps % ROLLOUT
        or any(not 1 <= h <= 600 for h in args.horizons)
        or any(not 0 <= c <= 1 for c in args.stall_costs)
        or any(not 0 <= s <= 0xFFFFFFFF for s in args.train_seeds)
    ):
        p.error("invalid sweep parameters")
    if args.workers < 1 or any(s < 0 or s > 0xFFFFFFFF - 9 for s in args.eval_seeds):
        p.error("invalid workers or evaluation seeds")
    if any(
        len(set(values)) != len(values)
        for values in (args.train_seeds, args.eval_seeds, args.horizons, args.stall_costs)
    ):
        p.error("duplicate sweep parameter")
    ensure_built(args.rl_tools)
    args.out.mkdir(parents=True)
    actors = []
    for horizon in args.horizons:
        for cost in args.stall_costs:
            for seed in args.train_seeds:
                folder = args.out / f"h{horizon}-c{cost:g}-s{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                actor = (folder / "actor.bin").resolve()
                output = subprocess.check_output(
                    [
                        EXE,
                        str(args.steps // ROLLOUT),
                        str(seed),
                        actor,
                        (folder / "training-eval.csv").resolve(),
                        str(cost),
                        str(horizon),
                        "actor",
                        "1001",
                    ],
                    cwd=OUT,
                    text=True,
                )
                (folder / "training.json").write_text(
                    json.dumps(
                        {
                            "steps": args.steps,
                            "seed": seed,
                            "horizon": horizon,
                            "stall_cost": cost,
                            "learner_output": output,
                        },
                        indent=2,
                    )
                    + "\n"
                )
                actors.append(actor)
    command = [
        sys.executable,
        "-m",
        "native.evaluate",
        "--out",
        str(args.out.resolve() / "comparison.json"),
        "--workers",
        str(args.workers),
        "--seeds",
        *map(str, args.eval_seeds),
    ]
    command.extend(["--rl-tools", str(args.rl_tools.resolve())])
    for actor in actors:
        command.extend(["--actor", str(actor)])
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
