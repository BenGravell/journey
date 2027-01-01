"""Build the headless batch library from the pinned PufferLib 5 interface."""

import argparse
import hashlib
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build/native"
REV = "64e45702080a4fd60873ba0fbd0de6f08a16520b"
BASE = f"https://raw.githubusercontent.com/PufferAI/PufferLib/{REV}/"
FILES = {
    "ini.h": (
        BASE + "src/ini.h",
        "cd4c83ba12ba40a7bef03ad810246cc0a5880f81e8566f6ac5a089b5c598859f",
    ),
    "pufferenv.h": (
        BASE + "src/pufferenv.h",
        "3324a670791e2b3e46cbe7d10d9233d52fbc258e0d7e37d5b0c470e580de880c",
    ),
    "raylib.h": (
        "https://raw.githubusercontent.com/raysan5/raylib/5.5/src/raylib.h",
        "afb287ecd313de61e0000921375190b7e1cc35cd381ad6caf914489473a3c871",
    ),
}
EVAL = {
    "puffercpu.c": (
        BASE + "src/puffercpu.c",
        "6bbcd2d5f37e133972f9bb6df45e3412b8b856893c23764e1ce77582550a7adf",
    ),
    "config/default.ini": (
        BASE + "config/default.ini",
        "7f493977f49f2537a59c18c2a283f062e5d6063d9e130c2d15f6be075cda1084",
    ),
}


def fetch(files):
    for name, (url, digest) in files.items():
        dest = OUT / name
        if dest.exists():
            data = dest.read_bytes()
        else:
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected contents for {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raylib", type=Path, help="Also compile the upstream evaluator with this libraylib.a"
    )
    parser.add_argument(
        "--wasm", action="store_true", help="Build the browser parity probe with clang and wasm-ld"
    )
    parser.add_argument(
        "--zig", type=Path, help="Use this Zig executable instead of clang for --wasm"
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    fetch(FILES)
    subprocess.run(["node", "native/scenario.mjs", OUT / "scenario.h"], cwd=ROOT, check=True)
    windows = sys.platform == "win32"
    cc = [os.environ.get("CC", "gcc"), "-std=gnu11", "-O3", "-I.", "-I" + str(ROOT / "native")]
    lib = "journey.dll" if windows else "journey.so"
    subprocess.run(
        [*cc, "-fPIC", "-shared", ROOT / "native/batch.c", "-lm", "-o", lib], cwd=OUT, check=True
    )
    subprocess.run(
        [
            *cc,
            "-fPIC",
            "-shared",
            "-DFREEWAY",
            "-fopenmp-simd",
            "-ffp-contract=off",
            "-fno-trapping-math",
            ROOT / "native/batch.c",
            "-lm",
            "-o",
            lib.replace("journey", "freeway"),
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
            [*compiler, "-O3", "-nostdlib", "-I.", "-c", ROOT / "native/wasm.c", "-o", "wasm.o"],
            cwd=OUT,
            check=True,
        )
        subprocess.run(
            [*linker, "--no-entry", "--allow-undefined", "wasm.o", "-o", "journey.wasm"],
            cwd=OUT,
            check=True,
        )
    if args.raylib:
        fetch(EVAL)
        deps = (
            ["-lopengl32", "-lgdi32", "-lwinmm"]
            if windows
            else ["-lGL", "-lpthread", "-ldl", "-lrt", "-lX11"]
        )
        for name, stem in (("journey", "eval"), ("freeway", "eval-freeway")):
            config = (
                (ROOT / "native/journey.ini")
                .read_text()
                .replace("env_name = journey", f"env_name = {name}")
            )
            (OUT / f"config/{name}.ini").write_text(config)
            exe = OUT / (stem + (".exe" if windows else ""))
            subprocess.run(
                [
                    *cc,
                    "-fopenmp-simd",
                    "-ffp-contract=off",
                    "-fno-trapping-math",
                    "-DPUFFERCPU_EVAL_MAIN",
                    f'-DENV_HEADER="{name}.h"',
                    f'-DPUFFER_ENV_NAME="{name}"',
                    "puffercpu.c",
                    args.raylib.resolve(),
                    *deps,
                    "-lm",
                    "-o",
                    exe,
                ],
                cwd=OUT,
                check=True,
            )
            subprocess.run(
                [exe, name, "--headless", "--eval_episodes=4"], cwd=OUT, check=True, timeout=30
            )


if __name__ == "__main__":
    main()
