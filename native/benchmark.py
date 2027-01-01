"""Benchmark PufferLib transitions including shared buffers and automatic resets."""

from statistics import median
from time import perf_counter

import numpy as np

from .batch import Native


def main():
    for width in (1, 16, 128, 4096):
        env = Native(width)
        try:
            env.reset()
            rng = np.random.default_rng(42)
            actions = rng.integers(6, size=(256, width))
            # Include buffer copies but exclude policy sampling and SB3 bookkeeping.
            ticks = max(256, 100000 // width)
            times = []
            for trial in range(4):
                start = perf_counter()
                for i in range(ticks):
                    env.actions[:] = actions[i % 256]
                    env.advance()
                if trial:
                    times.append(perf_counter() - start)
            start = perf_counter()
            for _ in range(1000):
                env.reset()
            reset_us = (perf_counter() - start) * 1000
            print(
                f"{width:4} worlds {ticks * width / median(times):10.0f} steps/s {reset_us:7.2f} us/reset"
            )
        finally:
            env.close()


if __name__ == "__main__":
    main()
