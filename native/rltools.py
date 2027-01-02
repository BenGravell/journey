"""Build and run continuous Frenet PPO. The trainer and simulator run outside Python."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build/native"
REV = "b32d9985c65a5e098a6bbf190fd994962d288b99"
EXE = OUT / ("learner.exe" if sys.platform == "win32" else "learner")
ROLLOUT = 8192


def build(repo):
    repo = repo.resolve()
    if not repo.exists():
        subprocess.run(["git", "init", repo], check=True)
    if not (repo / "include/rl_tools").is_dir():
        if any(f.name != ".git" for f in repo.iterdir()):
            raise ValueError("Choose a fresh RLtools directory")
        subprocess.run(
            [
                "git",
                "-C",
                repo,
                "fetch",
                "--depth=1",
                "https://github.com/rl-tools/rl-tools.git",
                REV,
            ],
            check=True,
        )
        subprocess.run(["git", "-C", repo, "checkout", "--detach", REV], check=True)
    if subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip() != REV:
        raise ValueError("Expected RLtools " + REV)
    subprocess.run(
        [
            os.environ.get("CC", "gcc"),
            "-std=c11",
            "-O3",
            "-fopenmp-simd",
            "-fno-trapping-math",
            "-ffp-contract=off",
            "-I.",
            "-c",
            ROOT / "native/frenet.c",
            "-o",
            "frenet.o",
        ],
        cwd=OUT,
        check=True,
    )
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++17",
            "-O3",
            "-march=native",
            "-ffp-contract=off",
            "-I" + str(repo / "include"),
            ROOT / "native/learner.cpp",
            "frenet.o",
            "-o",
            EXE,
        ],
        cwd=OUT,
        check=True,
    )


def ensure_built(repo, force=False):
    sources = [
        ROOT / "native" / name
        for name in (
            "rltools.py",
            "learner.cpp",
            "legendre.h",
            "observation.h",
            "frenet.h",
            "frenet.c",
            "city.h",
            "traffic.h",
            "actors.h",
        )
    ]
    sources.append(OUT / "graph.h")
    if (
        force
        or not EXE.exists()
        or any(p.stat().st_mtime_ns > EXE.stat().st_mtime_ns for p in sources)
    ):
        build(repo)


def recordings(trace, out, meta):
    logs = [
        dict(
            task="Journey-v0",
            format=2,
            graph=meta["hash"],
            config=dict(start=edge, seed=i + 1001),
            actions=[],
            frames=[],
        )
        for i, edge in enumerate([*meta["held"], 200, 837])
    ]
    with trace.open() as stream:
        for row in csv.reader(stream):
            log = logs[int(row[0])]
            log["actions"].append(list(map(float, row[1:11])))
            log["frames"].append(list(map(float, row[11:])))
    files = []
    episodes = []
    for log in logs:
        frames = log["frames"]
        last = frames[-1]
        adjustments = sum(int(f[11]) for f in frames)
        seed = log["config"]["seed"]
        episodes.append(
            dict(
                seed=seed,
                ticks=len(frames),
                progress=last[2],
                reason=["running", "collision", "arrival", "timeout"][int(last[8])],
                adjustments=adjustments,
                projection_rate=adjustments / len(frames),
                stopped_seconds=sum(f[3] < 0.5 for f in frames) * 0.1,
                reward=sum(f[12] for f in frames),
                continued=sum(f[52] > 1 for f in frames),
            )
        )
        path = out / f"episode-{seed}.json"
        path.write_text(json.dumps(log, allow_nan=False) + "\n")
        files.append(path)
    subprocess.run(["node", "native/verify.mjs", *files], cwd=ROOT, check=True)
    return episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--steps", type=int, default=65536)
    parser.add_argument("--actor", type=Path, help="Evaluate a saved actor without training")
    parser.add_argument("--build", action="store_true", help="Recompile the CPU trainer")
    parser.add_argument("--rl-tools", type=Path, default=ROOT / "build/rl-tools")
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % ROLLOUT or not 0 <= args.seed <= 0xFFFFFFFF:
        parser.error("Use a positive multiple of 8192 steps and an unsigned 32-bit seed")
    if not (OUT / "stockholm.wasm").is_file():
        parser.error("Run python -m native.build --wasm first")
    meta = json.loads((OUT / "stockholm.json").read_text())
    if hashlib.sha256((OUT / "stockholm.bin").read_bytes()).hexdigest() != meta["hash"]:
        parser.error("Graph hash mismatch")
    ensure_built(args.rl_tools, args.build)
    out = args.out.resolve()
    out.mkdir(parents=True)
    actor = args.actor.resolve() if args.actor else out / "actor.bin"
    iterations = 0 if args.actor else args.steps // ROLLOUT
    result = dict(
        task="Journey-v0",
        format=2,
        graph=meta["hash"],
        rltools=REV,
        seed=args.seed,
        steps=iterations * ROLLOUT,
    )
    with tempfile.TemporaryDirectory(dir=out) as directory:
        trace = Path(directory) / "trace.csv"

        def run(count, path):
            return subprocess.check_output(
                [EXE, str(count), str(args.seed), actor, path], cwd=OUT, text=True
            )

        stdout = run(iterations, trace)
        if iterations:
            seconds = float(
                next(line.split()[1] for line in stdout.splitlines() if line.startswith("seconds "))
            )
            profile = list(
                map(
                    float,
                    next(
                        line.split()[1:]
                        for line in stdout.splitlines()
                        if line.startswith("profile ")
                    ),
                )
            )
            result.update(
                seconds=seconds,
                sps=args.steps / seconds,
                profile_seconds=dict(
                    simulation=profile[0],
                    observation=profile[1],
                    forecast=profile[2],
                    learner=max(0, seconds - sum(profile)),
                ),
            )
            reload_path = trace.with_name("reload.csv")
            run(0, reload_path)
            if trace.read_bytes() != reload_path.read_bytes():
                raise RuntimeError("Actor reload mismatch")
        result["episodes"] = recordings(trace, out, meta)
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
