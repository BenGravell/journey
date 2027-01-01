> Historical experiment. The discrete tasks, checkpoints and commands on this page are retired. See [current training](training.md).

# Training throughput and native integration

A short CPU benchmark reached 1,003 masked Journey transitions/s in a batch of 128. Training with four worlds delivered about 530 transitions/s including policy updates. Keep the existing engine for the story and for replay validation. Prototype native simulation for larger training budgets.

## Reproduce

Follow the [training setup](training.md), then run from the Journey root with fresh output paths.

```sh
python -m journey_gym.benchmark --out runs/benchmark.json
python -m journey_gym.train --workers 1 --envs 4 --steps 16384 --episodes 6 --eval-horizon 256 --out runs/one
python -m journey_gym.train --workers 2 --envs 4 --steps 16384 --episodes 6 --eval-horizon 256 --out runs/two
```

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

## Learner results and correctness

SB3 2.9.2, CPU PyTorch 2.16.0, seed 23. Timings cover model.learn including rollout collection and updates. Each cell represents one run.

| Learner | Phase 4 seconds | Phase 5 one worker | Phase 5 two workers | Two-worker steps/s |
| --- | ---: | ---: | ---: | ---: |
| PPO | 51.17 | 30.79 | 30.50 | 537 |
| SPO | 55.22 | 31.26 | 30.08 | 545 |

World resets previously replaced the shared exit-track cache. Traffic uses track identity for car following, so a reset could change another world's traffic. Keeping that cache for the lifetime of the mapped route restored agreement across 4,800 randomized transitions and all 18 evaluation files. All 24 phase 4 recordings replayed. Retraining can produce different policies because the fix changes interleaved trajectories. PPO collided in 3/6 and SPO in 6/6 short held-out starts. Neither reached the destination. These samples do not establish driving quality.

## Optional vector adapters

Use separate Python environments with the corresponding upstream checkout importable alongside Journey. The base install stays independent of both. Each agent is an independent Stockholm world. Buffers are reused, so copy observations before the next step if retaining them. Completed slots reset immediately. The returned flags and episode statistics describe the finished episode. The observation describes the reset state. For terminal observations and SB3 time-limit bootstrapping use JourneyVecEnv.

### PufferDrive

[PufferDrive](https://emerge-lab.github.io/PufferDrive/) includes a [Python PufferLib fork](https://github.com/Emerge-Lab/PufferDrive/blob/02f1008c12f3920ba3cd076d5204b2747a8c5cb2/pufferlib/pufferlib.py). Install that checkout using its setup instructions. PufferJourney accepts discrete Journey action indices. The final 12 observation features are the legal-action mask. The vector masks indicate active agents.

```python
import numpy as np
from journey_gym.puffer import PufferJourney
from journey_gym.env import COAST

env = PufferJourney(count=8, workers=2, max_steps=256)
try:
    env.async_reset(seed=23)
    initial = env.recv()[0].copy()
    env.send(np.full(8, COAST, dtype=np.int32))
    obs, rewards, terminated, truncated, infos, ids, masks = env.recv()
finally:
    env.close()
```

### OpenGigaFlow

[OpenGigaFlow](https://github.com/OpenGigaflow/OpenGigaflow) uses a [Box-only vector API](https://github.com/OpenGigaflow/OpenGigaflow/blob/17ce7c294e0a365999bafd0539b96c1116693b57/opengigaflow/core.py). GigaJourney accepts 12 float32 scores per agent in [-1, 1] and picks the highest feasible score, breaking ties by first index. This action encoding requires its own policy head. Native driving checkpoints and reward scales are task-specific.

```python
import numpy as np
import opengigaflow.vector
from journey_gym import ACTIONS
from journey_gym.env import COAST
from journey_gym.giga import GigaJourney

env = opengigaflow.vector.make(GigaJourney, backend="Serial", env_kwargs={"count": 8})
try:
    obs, _ = env.reset(seed=23)
    scores = np.zeros((8, len(ACTIONS)), dtype=np.float32)
    scores[:, COAST] = 1
    obs, rewards, terminated, truncated, infos = env.step(scores)
finally:
    env.close()
```

Run `python -m unittest discover -s tests -p test_parallel.py -v` in each training environment. Missing optional packages skip their checks. Local smoke tests used the linked upstream Python buffer modules and OpenGigaFlow Serial. The Windows test simulated an existing resources symlink for the PufferDrive import. Native simulators, full third-party trainers, multiprocessing backends and CUDA remain unverified.

## Native experiment

See the [Phase 7 results](native.md) for the fixed-scenario PufferLib prototype. The original targets below refer to the full simulator.

At 545 steps/s, ten million transitions take roughly five hours. A one-hour goal would need about 2,778 sustained steps/s including updates. A short primitive-only result cannot establish that budget.

1. Freeze full trajectories for a freeway start, a crossing, a collision and an emergency reroute. Compare observations, legal actions, reward components, ordered contacts and checkpoints at every tick.
2. Build one CPU batch prototype using contiguous state and shared output buffers. Start with one leg, fixed traffic seeds and the existing action dictionary. Benchmark resets, memory and end-to-end learner speed at matched environment counts. Keep learned policy evaluation in the exact Journey viewer.
3. [PufferLib 5](https://github.com/PufferAI/PufferLib/tree/64e45702080a4fd60873ba0fbd0de6f08a16520b) targets a [native environment interface](https://puffer.ai/docs.html). Test a thin C binding on Linux if the CPU prototype meets parity. Evaluate a shared Rust kernel with a C ABI and browser WASM build before replacing any JS. Keep one production physics implementation.
4. Use PufferDrive or OpenGigaFlow as separate multi-agent benchmarks. Report agent decisions and world ticks separately. Test policy transfer only after defining compatible observations, actions and rewards. Keep all trainer dependencies outside the web bundle.
