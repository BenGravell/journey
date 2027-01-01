"""Build the continuous Stockholm simulator and optional offline viewer."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build/native"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wasm", action="store_true")
    parser.add_argument("--zig", type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    subprocess.run(["node", "native/graph.mjs", OUT], cwd=ROOT, check=True)
    subprocess.run(
        [
            os.environ.get("CC", "gcc"),
            "-std=c11",
            "-O3",
            "-shared",
            "-fPIC",
            "-fopenmp-simd",
            "-fno-trapping-math",
            "-ffp-contract=off",
            "-I.",
            ROOT / "native/frenet.c",
            "-lm",
            "-o",
            "frenet.dll" if os.name == "nt" else "frenet.so",
        ],
        cwd=OUT,
        check=True,
    )
    if args.wasm:
        compiler = (
            [args.zig.resolve(), "cc", "-target", "wasm32-freestanding"]
            if args.zig
            else ["clang", "--target=wasm32"]
        )
        linker = [args.zig.resolve(), "wasm-ld"] if args.zig else ["wasm-ld"]
        subprocess.run(
            [
                *compiler,
                "-O3",
                "-nostdlib",
                "-I.",
                "-c",
                ROOT / "native/city_wasm.c",
                "-o",
                "stockholm.o",
            ],
            cwd=OUT,
            check=True,
        )
        subprocess.run(
            [*linker, "--no-entry", "--allow-undefined", "stockholm.o", "-o", "stockholm.wasm"],
            cwd=OUT,
            check=True,
        )
        subprocess.run(["node", "native/viewer.mjs"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
