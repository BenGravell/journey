import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from .rltools import OUT, ROOT


class FrenetTests(unittest.TestCase):
    def test_motion_and_forecast(self):
        self.compile_and_run("frenet_test")

    def test_traffic(self):
        self.compile_and_run("actors_test")

    def compile_and_run(self, name):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "curves.exe"
            subprocess.run(
                [
                    os.environ.get("CC", "gcc"),
                    "-std=c11",
                    "-I.",
                    "-O3",
                    "-ffp-contract=off",
                    "-fopenmp-simd",
                    ROOT / "native" / (name + ".c"),
                    "-lm",
                    "-o",
                    exe,
                ],
                cwd=OUT,
                check=True,
            )
            subprocess.run([exe], cwd=OUT, check=True)
