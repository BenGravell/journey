> Historical experiment with a retired discrete task. Results apply to the revision linked below. See [current training](training.md) and [Phase 12 results](phase12.md) for Journey-v0.

# Phase 7 • Stockholm on PufferLib 5

The Phase 7 prototype ran a fixed lane-following scenario. The PufferLib 5 environment, SB3 batch driver and WebAssembly probe shared a C transition. The story used its JavaScript simulator and episode format.

## Scope

Leg 0, traffic seed 23, 50 decisions at 10 Hz. Action indices 0 through 5 choose lane-centre accelerations of −3, −1, 0, 1, 2 and 3 m/s². Observations contain speed / 35, station / 125, forward gap to actor 0 / 100, lead speed / 35 and elapsed ticks / 50. All six actions were available in the tested JS states. The JS reference checks the mask and rejects any mismatch. The native task has a fixed action set. The 104-feature, 12-action full Journey policies require a different network interface.

Scenario generation samples Journey's smoothed reference line and raw road and exports the lead vehicle's trajectory from a coasting run. The kernel integrates ego motion online using the same midpoint Frenet correction, computes station on the original road and tests the two oriented vehicle bodies. Reward uses the same progress, overspeed, comfort and collision terms as Journey Gym. The speed limit stays at 20 m/s.

This is a fixed traffic experiment. It does not simulate the other lanes, reactive traffic, pedestrians, emergency driving, route edits, expert scoring or arrival. The short horizon keeps the ego within the exported road and above zero speed. Expanding the horizon, seeds or actions requires revisiting these assumptions and the geometry bounds. A time limit is not a successful trip.

## Historical setup

The [original instructions and source for 0899beed2afe26431397b0a6d2034a3693589d89](https://github.com/BenGravell/journey/blob/0899beed2afe26431397b0a6d2034a3693589d89/docs/native.md) use the simulator and dependencies from that revision. For current commands see [Journey-v0 training](training.md).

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

[Phase 8](freeway.md) adds a separate reactive traffic task, CPU benchmarks, device options and held-out replay.
