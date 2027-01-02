# Training Journey

Use Node 24, Python 3.11+ in a virtual environment and GCC. Run commands from the repository root. Set `CC` to override GCC.

```sh
npm ci
python -m native.build
python -m pip install -e ".[train]"
```

The build produces the CPU simulator and atlas under `build/native`. For a non-editable install, set `JOURNEY_NATIVE_DIR` to that directory. The base install `python -m pip install -e .` is sufficient for Gymnasium alone. The `train` extra adds SB3 and PyTorch for training and itineraries. See the [map data credits](../journey_gym/DATA.md).

## Gymnasium and Stable-Baselines3

```sh
python -m journey_gym.train --algo ppo --worlds 8 --steps 65536 --out runs/ppo
python -m journey_gym.train --algo spo --worlds 8 --steps 65536 --out runs/spo
python -m journey_gym.train --algo ppo --parallel --worlds 4 --rollout-steps 2048 --minibatch 1024 --steps 65536 --out runs/parallel
```

The learner uses CPU by default. Choose `--device cuda`, `--device xpu` or `--device directml` with a compatible installation. The simulator always runs on CPU. On GCC x86 it dispatches the eight-car IDM updates to AVX-512, AVX2 or scalar code.

By default, SB3 steps eight worlds serially in `DummyVecEnv`. Pass `--parallel` to use `SubprocVecEnv`, which starts one process per world. Start with one world per physical core. The simulator process count is independent of the learner’s `--threads` setting. The default is one PyTorch thread. For the initial reset, the first world uses `--seed` (default 23) and each subsequent world increments it by one.

Each rollout collects `--worlds` × `--rollout-steps` transitions. The default is 64 steps per world. The parallel example collects 8,192 transitions per rollout with four processes. A longer rollout also increases the time between policy updates. The `--minibatch` size defaults to 64. It must be at least two and divide the rollout size. SB3 finishes the last rollout even if this exceeds `--steps`.

The commands save policies as `runs/ppo.zip`, `runs/spo.zip` and `runs/parallel.zip`. Both backends reset finished worlds and return the final observation in `info["terminal_observation"]`. SB3 uses it to estimate the remaining value at a time limit. See the [CPU measurements](throughput.md).

## Gymnasium episodes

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

Read the [control, observation and reward definitions](frenet.md). Pass `options={"start": edge}` to reset on a fixed directed edge. For a custom itinerary pass `route` with 1–2,048 connected directed edge IDs, plus optional `vehicle` (car or van) and `horizon` (1–36,000 ticks, default 600). The optional `traffic_seed` overrides the episode seed for route and traffic generation. The reset info records the actual start and seed. Step info reports the reason, progress in metres, edge, contact code and whether the planner adjusted the command. Collision and arrival terminate an episode. A timeout truncates it.

## Point-to-point drives

Use the saved SB3 policy to drive the shortest legal path by distance. The example uses directed edges from the bundled graph. Substitute reachable edge IDs from your own build if you regenerate the atlas.

```sh
python -m native.itinerary 40821 44980 --model runs/ppo.zip --out runs/drive.json
```

The CLI defaults to 12,000 ticks. Use `--vehicle van` for van limits. Omit `--model` for zero controls, which target the midpoint of the legal travel side while coasting. The recording ends at collision, arrival or timeout. Use the JSON file for replay.

## Offline replay

Build the WebAssembly viewer with Clang and wasm-ld, or use Zig. This command also rebuilds the CPU simulator.

```sh
python -m native.build --wasm
node native/verify.mjs runs/drive.json
```

For Zig use `python -m native.build --wasm --zig /path/to/zig`. Open `build/native/replay.html` and select **Open recording** to load the JSON. Both the viewer and the command-line verifier check all 56 frame values against JavaScript and WebAssembly within 10⁻⁶. The [story viewer](episodes.md) uses its own expert recordings.

## RLtools PPO

The native experiments also require Git, G++ and the WebAssembly build above. Set `CXX` to override G++. The trainer fetches pinned RLtools headers on first use and builds a host-specific CPU executable. Supply an existing pinned checkout with `--rl-tools`.

```sh
python -m native.rltools --steps 65536 --seed 23 --out runs/first
python -m native.rltools --actor runs/first/actor.bin --out runs/reloaded
```

RLtools PPO runs 128 worlds with 64 steps per rollout, four optimization epochs and batches of 1,024 samples. Use a fresh output directory and a positive multiple of 8,192 steps. The runner measures training separately from compilation and evaluation. It saves inference weights in `actor.bin`, reloads them and requires identical evaluation traces. The `--actor` command evaluates an existing actor. Both commands write `metrics.json` and ten verified episode files.

## Matched evaluation and curricula

```sh
python -m native.evaluate --out runs/compare.json --workers 3 --actor runs/first/actor.bin
python -m native.sweep --out runs/phase12 --steps 65536 --train-seeds 23 24 25 --eval-seeds 1001 2001 3001 --horizons 200 600 --stall-costs 0 0.15 --workers 3
node native/expert-coverage.mjs
```

The evaluator runs the native CPU executable in parallel processes. Its `--workers` setting controls evaluation jobs. The sweep trains policies sequentially and uses these workers for the final comparison. Each seed selects a block of ten held-out starts. Use repeated `--actor` arguments to compare RLtools `actor.bin` files with coasting and full braking. For SB3 ZIP files use [point-to-point drives](#point-to-point-drives). The output preserves per-trip progress, stopped time, reward, adjustments, projection rate and termination. The sweep starts each policy from scratch. At the midpoint of training, new episodes switch from the requested horizon to 600 ticks. Evaluation always uses the same 600-tick limit and 0.15 low-speed cost. See the [experiment results](phase12.md).

## Checks

```sh
python -m unittest discover -s tests -v
python -m unittest native.test_frenet -v
python -m native.audit
node native/verify.mjs tests/legendre-policy.json
```

The audit checks legal adjacency and one transition from every directed edge. This measures start coverage only. The evaluation suite uses eight sector starts and two multilane approaches (edges 200 and 837). These starts are excluded from random training starts. A training route can still pass through them.
