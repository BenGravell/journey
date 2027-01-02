# Training Journey

Use a source checkout with Node 24, Python 3.11+, Git, GCC and G++. WebAssembly builds also need Clang with the wasm32 target and wasm-ld, or Zig. Run from the repository root in a virtual environment.

```sh
npm ci
python -m native.build --wasm
python -m native.rltools --steps 65536 --seed 23 --out runs/first
python -m native.rltools --actor runs/first/actor.bin --out runs/reloaded
```

With Zig use `python -m native.build --wasm --zig /path/to/zig`. Set CC and CXX to override GCC and G++. The trainer fetches the pinned RLtools headers on first use and builds a host-specific CPU executable. Supply an existing pinned checkout with --rl-tools. The simulator dispatches eight-car IDM updates to AVX-512, AVX2 or scalar code on GCC x86. The C++ adapter uses RLtools PPO with 64-step rollouts. Use a new run directory and a positive multiple of 8192 steps.

The runner measures training separately from compilation and evaluation. It reloads the actor and requires identical evaluation traces. Each run includes metrics.json and ten episode files. Open build/native/replay.html locally and load an episode. It checks all 56 frame values per tick against the WASM kernel within 1e-6 and draws the proposed trajectory. The main story viewer handles its own expert recordings.

## Gymnasium and Stable Baselines

```sh
python -m pip install -e ".[train]"
python -m journey_gym.train --algo ppo --worlds 8 --steps 65536 --out runs/ppo
python -m journey_gym.train --algo spo --worlds 8 --steps 65536 --out runs/spo
```

The Python package uses the compiled shared library and atlas from build/native. Set JOURNEY_NATIVE_DIR to that directory when using a non-editable install. A CPU-only build without the viewer is available via `python -m native.build`. SB3 uses CPU by default. Choose --device cuda, xpu or directml only with a compatible installation. These experimental options change the learner device. The simulator stays on CPU.

```python
import gymnasium as gym
import journey_gym

with gym.make("Journey-v0", record=True) as env:
    obs, config = env.reset(seed=23)
    while True:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated or truncated:
            break
    log = env.unwrapped.recording()
```

Read the [control, observation and reward definitions](frenet.md). Use reset options with start for a fixed directed edge or route for a list of connected edges. Explicit itineraries accept vehicle (car or van) and horizon (1–36000 ticks). The optional traffic_seed overrides the episode seed for route and traffic generation.

For a point-to-point drive use `python -m native.itinerary START GOAL --model runs/ppo.zip --out drive.json`, replacing START and GOAL with reachable directed segment IDs. Omit --model for zero controls. This targets the midpoint of the legal travel side while coasting. Use --vehicle van for van limits.

The optional PufferDrive fork and OpenGigaFlow Python wrappers accept one ten-vector per world through journey_gym.puffer.PufferJourney and journey_gym.giga.GigaJourney. Their shared adapter steps independent C worlds serially and automatically resets completed episodes.

## Matched evaluation and curricula

```sh
python -m native.evaluate --out runs/compare.json --workers 3 --actor runs/first/actor.bin
python -m native.sweep --out runs/phase12 --steps 65536 --train-seeds 23 24 25 --eval-seeds 1001 2001 3001 --horizons 200 600 --stall-costs 0 0.15 --workers 3
node native/expert-coverage.mjs
```

The evaluator runs the native CPU executable in parallel processes. Each seed selects a block of ten held-out starts. Use repeated `--actor` arguments to compare saved RLtools actors with coasting and full braking. The output preserves per-trip progress, stopped time, reward, adjustments, projection rate and termination. The sweep starts each policy from scratch. At the midpoint of training, new episodes switch from the requested horizon to 600 ticks. Evaluation always uses the same 600-tick limit and 0.15 low-speed cost. See the [experiment results](phase12.md).

## Checks

```sh
python -m unittest discover -s tests -v
python -m unittest native.test_frenet -v
python -m native.audit
node native/verify.mjs tests/legendre-policy.json
```

The audit checks legal adjacency and one transition from every directed edge. This measures start coverage only. The evaluation suite samples ten starts and cannot establish generalization across Stockholm.
