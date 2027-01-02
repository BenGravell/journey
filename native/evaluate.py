"""Run matched held-out Journey-v0 policy comparisons in parallel processes."""

import argparse
import concurrent.futures
import csv
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from .rltools import EXE, OUT, ROOT, ensure_built

FIELDS = (
    "case",
    "start",
    "seed",
    "ticks",
    "progress",
    "stopped_seconds",
    "reward",
    "adjustments",
    "reason",
)
REASONS = ("running", "collision", "arrival", "timeout")


def run_case(job):
    name, actor, seed = job
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "summary.csv"
        subprocess.run(
            [
                EXE,
                "0",
                "0",
                actor or "-",
                path,
                "0.15",
                "600",
                "actor" if actor else name,
                str(seed),
            ],
            cwd=OUT,
            check=True,
            capture_output=True,
        )
        with path.open(newline="") as stream:
            rows = []
            for row in csv.reader(stream):
                values = [
                    int(x) if i in (0, 1, 2, 3, 7, 8) else float(x) for i, x in enumerate(row)
                ]
                record = dict(zip(FIELDS, values))
                record["reason"] = REASONS[record["reason"]]
                record["projection_rate"] = record["adjustments"] / record["ticks"]
                rows.append(record)
            return name, seed, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--actor",
        action="append",
        type=Path,
        default=[],
        help="Saved actor; repeat for multiple policies",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[1001, 2001, 3001])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rl-tools", type=Path, default=ROOT / "build/rl-tools")
    args = p.parse_args()
    if args.workers < 1 or any(s < 0 or s > 0xFFFFFFFF - 9 for s in args.seeds):
        p.error("invalid workers or seeds")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("seeds must be unique")
    meta = json.loads((OUT / "stockholm.json").read_text())
    if hashlib.sha256((OUT / "stockholm.bin").read_bytes()).hexdigest() != meta["hash"]:
        raise ValueError("Graph hash mismatch")
    ensure_built(args.rl_tools)
    if any(not a.is_file() for a in args.actor):
        p.error("missing actor file")
    policies = [("coast", None), ("brake", None)] + [
        (str(a.resolve()), str(a.resolve())) for a in args.actor
    ]
    if len({n for n, _ in policies}) != len(policies):
        p.error("duplicate policies")
    jobs = [(n, a, seed) for n, a in policies for seed in args.seeds]
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        results = list(pool.map(run_case, jobs))
    data = {
        "task": "Journey-v0",
        "format": 2,
        "graph": meta["hash"],
        "seeds": args.seeds,
        "policies": {
            n: [row for name, _, rows in results if name == n for row in rows] for n, _ in policies
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
