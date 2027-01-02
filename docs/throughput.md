# Journey-v0 training throughput

The [training guide](training.md) covers SB3 PPO and SPO, including the `--parallel` option, and the native RLtools PPO runner.

## CPU measurements

The tests ran on Windows with four physical CPU cores. The serial SB3 runs used Python 3.12.13, NumPy 2.6.0, Gymnasium 1.4.0, PyTorch 2.16.0 and SB3 2.9.2.

For simulation alone, `DummyVecEnv` reached 20,638 transitions/s at eight worlds and 24,688 at 128 worlds. Each result is the median of five blocks after warm-up, with 768 ticks per block at eight worlds or 192 at 128. Controls were sampled uniformly in [−0.3, 0.3] with NumPy seed 42. Timings included automatic resets.

For training, each run collected 32,768 transitions across 128 worlds. Both PPO implementations used 64 steps per rollout, four epochs and a minibatch of 1,024. The SB3 benchmark used separate two-layer, 64-unit ReLU networks for the actor and critic. The training CLI uses SB3’s default policy and ten epochs. Timings include rollout collection and optimization. They exclude startup, compilation and evaluation.

| Learner | PyTorch threads | Median transitions/s | Range across seeds 23–25 |
| --- | ---: | ---: | ---: |
| SB3 PPO | 1 | 13,071 | 10,346–13,854 |
| SB3 PPO | 4 | 12,129 | 12,128–12,331 |
| RLtools PPO | C++ | 4,769 | 4,237–4,854 |

The [Phase 12 evaluation](phase12.md) covers driving quality for RLtools. The SB3 measurements cover `DummyVecEnv`. The [parallel option](training.md#gymnasium-and-stable-baselines3) uses `SubprocVecEnv` with one process per world.

## Phase 5 discrete benchmarks

The following measurements used the retired JavaScript training task. See the [original experiment and commands](https://github.com/BenGravell/journey/blob/d583d22f26e0b3b43a1b279e4f3eb63cd1f51340/docs/throughput.md) for the corresponding source. The later [Phase 7 PufferLib 5 prototype](native.md) used a separate native interface.

Windows 11, Core i5-11300H, Python 3.12.13, Node 24.22.3. The baseline uses the phase 4 planner with profiling enabled. The second sample uses sparse proposal generation and a per-tick path cache. Both use a single persistent Node process per row. The subsequent exit-track fix is included in the learner comparisons below. These short timings can vary with CPU load and JIT warmup.

| Mode | Worlds | Before steps/s | After steps/s | After reset ms | Node peak MiB | Transport |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| expert | 1 | 45 | 39 | 1.5 | 725 | 12.1% |
| expert | 16 | 61 | 54 | 8.2 | 722 | 2.0% |
| expert | 128 | 74 | 71 | 25.4 | 1055 | 0.5% |
| primitive | 1 | 301 | 1084 | 0.8 | 391 | 36.9% |
| primitive | 16 | 360 | 1759 | 4.6 | 388 | 26.3% |
| primitive | 128 | 361 | 2743 | 20.3 | 394 | 23.5% |
| gym | 1 | 205 | 388 | 2.1 | 386 | 28.5% |
| gym | 16 | 274 | 708 | 17.6 | 396 | 15.4% |
| gym | 128 | 297 | 1003 | 230.4 | 538 | 9.0% |

Expert scores the full menu. Primitive executes coast directly. Gym uses the 12-action mask, observation encoder and reward function. Each trial starts on leg 0, 2 or 8 with seeds 1000 + slot. After two warmup ticks the benchmark times three trials of 32, 2 or 2 ticks per world at widths 1, 16 or 128 respectively. Each step represents one ego decision. These short samples exclude startup, resets, learning and rendering. Reset is the median for the whole batch. Gym resets slots individually. Memory is process peak RSS including startup, excluding Python. Transport estimates the fraction of total step time spent in the bridge outside Node command execution, including JSON, pipes and scheduling.

Gym peak Node RSS at width 128 fell from 1,368 to 538 MiB. Most time still goes into simulation. Expert throughput declined in this sample and warrants repeated longer measurements before tuning the full planner. Each extra worker loads its own atlas. Keep worker count small and measure memory on the training host.

### Phase 5 learner results and correctness

SB3 2.9.2, CPU PyTorch 2.16.0, seed 23. Timings cover model.learn including rollout collection and updates. Each cell represents one run.

| Learner | Phase 4 seconds | Phase 5 one worker | Phase 5 two workers | Two-worker steps/s |
| --- | ---: | ---: | ---: | ---: |
| PPO | 51.17 | 30.79 | 30.50 | 537 |
| SPO | 55.22 | 31.26 | 30.08 | 545 |

World resets previously replaced the shared exit-track cache. Traffic uses track identity for car following, so a reset could change another world's traffic. Keeping that cache for the lifetime of the mapped route restored agreement across 4,800 randomized transitions and all 18 evaluation files. All 24 phase 4 recordings replayed. Retraining can produce different policies because the fix changes interleaved trajectories. PPO collided in 3/6 and SPO in 6/6 short held-out starts. Neither reached the destination. These samples do not establish driving quality.
