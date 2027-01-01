# Phase 7 • Stockholm on PufferLib 5

The prototype runs a single lane-following scenario with a C transition shared by the [PufferLib environment](../native/journey.h), [SB3 batch driver](../native/batch.py) and [WebAssembly probe](../native/wasm.c). Production JavaScript, the web package and the recording schema are unchanged. No native compiler or Python dependency is required to deploy the story.

## Scope

Leg 0, traffic seed 23, 50 decisions at 10 Hz. Action indices 0 through 5 choose lane-centre accelerations of −3, −1, 0, 1, 2 and 3 m/s². Observations contain speed / 35, station / 125, forward gap to actor 0 / 100, lead speed / 35 and elapsed ticks / 50. All six actions were available in the tested JS states. The JS reference checks the mask and rejects any mismatch. The native task has a fixed action set. The 104-feature, 12-action full Journey policies require a different network interface.

[Scenario generation](../native/scenario.mjs) samples Journey's smoothed reference line and raw road and exports the lead vehicle's trajectory from a coasting run. The kernel integrates ego motion online using the same midpoint Frenet correction, computes station on the original road and tests the two oriented vehicle bodies. Reward uses the same progress, overspeed, comfort and collision terms as Journey Gym. The speed limit stays at 20 m/s.

This is a fixed traffic experiment. It does not simulate the other lanes, reactive traffic, pedestrians, emergency driving, route edits, expert scoring or arrival. The short horizon keeps the ego within the exported road and above zero speed. Expanding the horizon, seeds or actions requires revisiting these assumptions and the geometry bounds. A time limit is not a successful trip.

## Build and run

Use the [training environment](training.md#setup), Node 24, Python 3.12 and GCC on Linux or MinGW-w64 on Windows. Run from the repository root. The initial build downloads digest-checked headers from [PufferLib revision 64e4570](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferenv.h) and [raylib 5.5](https://github.com/raysan5/raylib/tree/5.5). The files are cached under ignored build/native. Rebuild after engine or scenario changes.

```sh
python -m native.build
python -m unittest native.test_batch -v
python -m native.benchmark
python -m native.train --backend js --algo ppo --worlds 16 --steps 8192 --out runs/js-ppo
python -m native.train --backend native --algo ppo --worlds 16 --steps 8192 --out runs/native-ppo
python -m native.train --backend native --worlds 128 --steps 131072 --out runs/long-ppo
```

Use a new output directory per run. Substitute `--algo spo` to repeat the comparison with SPO. Training uses Stable-Baselines3 with a single native call per vector tick. The C adapter writes directly to NumPy-backed PufferLib Agent buffers and autoresets each world. The wrapper copies observations on return for SB3 rollout storage and supplies final observations for timeout bootstrapping. PufferLib's terminal flag follows its CPU example and indicates true collision termination only. Run training and benchmarking in separate processes to isolate memory measurements.

### Upstream evaluator

To compile and run the pinned upstream [puffercpu.c](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/puffercpu.c) with the Journey header, supply the matching static raylib 5.5 library for your platform.

```sh
python -m native.build --raylib /path/to/libraylib.a
```

This runs four headless episodes without weights. It checks PufferLib initialization, stepping, reset and logging. For an upstream checkout at the pinned revision, put native/journey.h, native/drive.h and the generated build/native/scenario.h in ocean/journey/ and native/journey.ini in config/. Use `./build.sh journey --cpu` for the upstream CPU build. Rendering is intentionally empty. Use the Journey viewer for visual inspection. CUDA training and direct PuffeRL checkpoint loading have not been tested. SB3 model ZIP files use a separate format.

### Browser and replay checks

The learner evaluates its deterministic policy in C and feeds its chosen IDs to Journey JS. Export stops on action, pose, reward or termination drift. JS supplies the complete actor checkpoints, revalidates the recording and writes episode.json. Open this file with **Open replay**. The committed [test recording](../tests/native-policy.json) is from the longer PPO run.

```sh
python -m native.build --wasm
npm run build
npm run test:browser
```

The optional probe requires Clang with a wasm32 backend and wasm-ld, or add `--zig /path/to/zig` to use Zig 0.13. Chromium tests the shared C transitions against JS for both the learned policy and the collision episode. Only tests load this module. The viewer itself exercises the existing production replay path.

## Measurements

Windows 11, Core i5-11300H, GCC 12.2, Python 3.12, CPU Torch 2.16, SB3 2.9.2, Node 24.22.3. Per learner, one run of 8,192 transitions with 16 worlds, seed 23, 64 steps per rollout per world, 64 samples per minibatch and four epochs. Throughput includes model.learn and resets. It excludes compilation, process startup, checkpoint saves and replay generation. The JS reference uses the same actions, features and learner but computes Journey's full traffic and checks feasibility. These comparisons measure the entire specialization, including reduced simulation work.

| Learner | JS steps/s | Native steps/s | Speedup | Python peak MiB JS / native | JS worker peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| PPO | 957 | 3,792 | 3.96× | 290 / 289 | 883 |
| SPO | 856 | 3,926 | 4.59× | 289 / 289 | 835 |

Peak working sets are per process and may occur at different times. Native training uses no Node worker until export. Both short native policies collided on deterministic evaluation. The 131,072-step PPO run at 128 worlds took 28.24 seconds (4,641 steps/s) and reached the time limit without contact. All starts share the same traffic. These numbers say nothing about generalization.

| Worlds | Native transitions/s without learning | Batch reset µs |
| ---: | ---: | ---: |
| 1 | 174,028 | 2.19 |
| 16 | 787,511 | 1.65 |
| 128 | 1,740,317 | 2.05 |
| 4,096 | 1,481,241 | 49.05 |

Simulation-only figures are the median of three runs after warmup. They include copying pregenerated action indices, Python-to-C calls, output buffer writes and automatic resets. They exclude inference, optimization and SB3 bookkeeping. Reset timings average 1,000 batch resets including the returned observation copy.

**Parity gate.** Ten worlds over two episodes each covered 1,000 transitions with constant and randomized actions. The test compares observations, rear-axle pose, speed, station and final observations at absolute tolerance 1e-6 and rewards at 1e-5. Collision flags, time limits, requested action IDs in JS and the frozen collision contacts must match. The upstream evaluator completed 200 steps across four episodes.

[Phase 8](migration.md#phase-8-reactive-traffic-and-lane-changes) adds reactive traffic, held-out seeds and lane changes before evaluating GPU acceleration. The plan includes per-tick comparison, browser replay and separate timings for simulation, inference and learner updates.
