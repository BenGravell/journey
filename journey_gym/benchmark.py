"""Profile the Journey simulator separately from the learner."""

import argparse
import json
import platform
import statistics
import subprocess
from pathlib import Path
from time import perf_counter

from .bridge import Bridge
from .env import ACTIONS, COAST, JourneyEnv


def measure(mode, width, repeats, minimum):
    start = perf_counter()
    gym = mode == "gym"
    bridge = Bridge(ACTIONS if gym else ())
    startup = perf_counter() - start
    try:
        envs = [JourneyEnv(slot=i, bridge=bridge) for i in range(width)]
        ticks = max(2, (minimum + width - 1) // width)
        samples = []
        for trial in range(-1, repeats):
            leg = (0, 2, 8)[trial % 3]
            configs = [dict(leg=leg, seed=1000 + i) for i in range(width)]
            start = perf_counter()
            if gym:
                for env, config in zip(envs, configs, strict=True):
                    env.reset(options={"leg": leg, "traffic_seed": config["seed"]})
            else:
                bridge.batch([dict(slot=i, op="reset", config=c) for i, c in enumerate(configs)])
            reset = perf_counter() - start
            compute = transport = 0.0
            start = perf_counter()
            for _ in range(2 if trial < 0 else ticks):
                if gym:
                    commands = [env._command(COAST) for env in envs]
                else:
                    action = "expert" if mode == "expert" else ACTIONS[COAST]
                    commands = [dict(slot=i, op="step", id=action) for i in range(width)]
                send = perf_counter()
                replies = bridge.batch(commands, profile=True)
                elapsed = perf_counter() - send
                engine = bridge.last_profile["milliseconds"] / 1000
                compute += engine
                transport += elapsed - engine
                for env, reply in zip(envs, replies, strict=True):
                    if reply["terminated"] or reply["truncated"]:
                        raise RuntimeError("Episode ended during sample. Lower --minimum.")
                    if gym:
                        env._accept(reply, ACTIONS[COAST])
            duration = perf_counter() - start
            if trial >= 0:
                samples.append(
                    dict(
                        leg=leg,
                        seconds=duration,
                        reset_ms=1000 * reset,
                        node_ms=compute * 1000,
                        transport_ms=1000 * transport,
                        peak_mib=bridge.last_profile["peakKiB"] / 1024,
                    )
                )
        total = sum(row["seconds"] for row in samples)
        steps = ticks * width * repeats
        return dict(
            mode=mode,
            batch=width,
            steps=steps,
            steps_s=steps / total,
            startup_ms=startup * 1000,
            reset_ms=statistics.median(r["reset_ms"] for r in samples),
            transport_pct=sum(r["transport_ms"] for r in samples) / (10 * total),
            node_pct=sum(r["node_ms"] for r in samples) / (10 * total),
            peak_mib=max(r["peak_mib"] for r in samples),
            samples=samples,
        )
    finally:
        bridge.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 16, 128])
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["expert", "primitive", "gym"],
        default=["expert", "primitive", "gym"],
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--minimum", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(*args.batches, args.minimum, args.repeats) < 1:
        parser.error("All counts must be positive")
    report = dict(
        python=platform.python_version(),
        node=subprocess.check_output(["node", "-v"], text=True).strip(),
        platform=platform.platform(),
        rows=[],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        for batch in args.batches:
            row = measure(mode, batch, args.repeats, args.minimum)
            report["rows"].append(row)
            print(mode, batch, round(row["steps_s"], 1), "steps/s", flush=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
