> Historical experiment. The discrete tasks, checkpoints and commands on this page are retired. See [current training](training.md).

# Freeway-v2 CPU training

This Phase 8 experiment uses the PufferLib 5 native environment API for batched simulation and Stable-Baselines3 for PPO and SPO. The [Phase 7 build instructions](native.md) still apply. The optional upstream CPU evaluator runs both tasks with untrained policies. Browser WASM is a parity test only. The story still needs only the JavaScript package.

## Run

From Journey with the train dependencies, Node and GCC installed, use a fresh output directory per run.

~~~sh
python -m native.build
python -m unittest native.test_batch native.test_freeway -v
python -m native.sweep --repeats 3
python -m native.train --backend freeway --algo spo --steps 65536 --worlds 128 --out runs/spo128
python -m native.train --backend freeway --algo ppo --steps 65536 --worlds 128 --out runs/ppo128
~~~

Each run saves model.zip, metrics.json and a standard episode file per held-out seed. The trainer reloads the checkpoint, checks its task version and validates every evaluation tick against live JavaScript before exporting recordings. Open episode-77.json through the viewer's replay file input. To run the browser checks, build with `python -m native.build --wasm` before the production web build and `npm run test:browser`.

Use `--simd auto` (default), `scalar`, `avx2` or `avx512`. GCC x86 builds dispatch the eight-car IDM acceleration calculation to AVX-512F, AVX2 or scalar in that order. Other builds use portable C. Unsupported explicit modes fail. PyTorch selects its own CPU kernels independently. Freeway defaults to four learner threads and the largest power-of-two minibatch up to 1,024 dividing the rollout of 64 steps per world. Override with `--threads` and `--minibatch`. See [experimental learner devices](training.md#learner-devices) for CUDA, XPU and DirectML opt-in. No accelerator was tested here.

## Scope and parity

Stockholm leg 0 runs for up to 60 ticks at 10 Hz. Training slots rotate through seeds 1, 12, 20, 30, 32, 33, 50 and 51 on automatic reset. Explicit batch reset restores the starting sequence. Evaluation fixes seeds 72, 77, 80 and 123. Each has eight through vehicles with reactive car following and no scheduled NPC lane changes during this interval. Scenario export checks the seed assumptions and road extent. The 400 samples cover up to 156 m of ego travel plus 212.5 m of motion lookahead. Longer drives and other traffic patterns require a new validation pass.

The ten actions are Journey IDs a:0:A then a:-2:A, each with acceleration A from -1 to 3 m/s². Both lane targets are within the road. Every index is feasible in the tested live states. Occupied lanes can still cause collisions. The 28 float inputs are speed / 40, station / 160, lateral displacement / 5, tick / 60, then each actor's ego-relative forward and left coordinates / 320 and / 64 and speed / 40 in ID order. Phase 7 and full Journey policies have different spaces.

Tests compare selected IDs, masks, actor order, traffic contact types/counts and terminal ticks exactly. Pose, speed, observation and reward terms use absolute tolerance 1e-6 and total reward 1e-5. A stopped-leader C fixture separately exercises stopping and restarting. The browser test checks the held-out PPO collision on seed 77 at tick 36, including WASM ego and traffic poses. Time limits indicate survival to six seconds only.

## Measurements

Intel Core i5-11300H, Windows, CPU PyTorch 2.16, SB3 2.9.2, AVX-512 auto dispatch. One 65,536-transition run per setting, training seed 23, four epochs, 256 optimizer updates. Peak process memory and training time exclude subsequent evaluation. Driving metrics average four deterministic held-out episodes, ending at first contact or timeout. All choices matched the recorded actions.

| Learner | Worlds | Steps/s | Peak MiB | Collisions / timeouts | Progress m | RMS acceleration m/s² | Return |
|---|---:|---:|---:|---:|---:|---:|---:|
| PPO | 16 | 12,144 | 294 | 0 / 4 | 83.94 | 1.07 | 41.63 |
| SPO | 16 | 13,259 | 294 | 0 / 4 | 83.94 | 1.07 | 41.63 |
| PPO | 128 | 29,633 | 296 | 2 / 2 | 102.91 | 1.08 | -1.92 |
| SPO | 128 | 25,850 | 296 | 0 / 4 | 90.97 | 1.30 | 44.97 |

| Run | C step + packed observations (s) | VecEnv handling (s) | Policy forward (s) | Updates (s) | Other rollout work (s) |
|---|---:|---:|---:|---:|---:|
| PPO 16 | 0.166 | 0.179 | 2.637 | 1.742 | 0.672 |
| SPO 16 | 0.155 | 0.162 | 2.420 | 1.588 | 0.617 |
| PPO 128 | 0.101 | 0.030 | 0.408 | 1.501 | 0.172 |
| SPO 128 | 0.112 | 0.037 | 0.479 | 1.699 | 0.208 |

The 128-world sweep used medians of three trials. Raw simulation including action copies and native observation writes reached 920k scalar, 611k AVX2 and 898k AVX-512 steps/s. An earlier sweep gave 918k, 931k and 898k respectively. There is no consistent SIMD gain for this small kernel. The learner dominates. At 1,024 samples per update, 8,192-step PPO reached 20.9k, 21.3k and 29.8k steps/s with one, two and four threads. One thread with 64 samples reached 3.1k but made 512 updates versus 32. Changing batch width also changes rollout length in samples and how often the policy refreshes. Repeat across more seeds and equal training budgets before choosing a policy for driving.
