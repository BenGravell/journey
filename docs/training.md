# Training in Stockholm

Journey supports Gymnasium, Stable-Baselines3 (SB3) PPO and an SB3 implementation of [Simple Policy Optimization by Xie et al.](https://arxiv.org/abs/2401.16025v9). This task runs the existing 10 Hz JavaScript simulator. It has one controlled vehicle and scripted traffic.

## Setup

Use Python 3.11 or later and Node.js 24 on PATH. The Python package includes headless simulation code and road JSON. It runs without a browser, npm install or the raster atlas. See the [map data credits](../journey_gym/DATA.md). In a fresh virtual environment install the base package with `python -m pip install .`, or include training as follows.

```sh
python -m pip install ".[train]"
python -m unittest discover -s tests -v
```

For CPU PyTorch with uv, use `uv venv --python 3.12`, activate that environment and run `uv pip install --torch-backend cpu ".[train]"`. Run commands from the repository root. The viewer separately uses `npm ci` and `npm run dev`. Keep Python wheels in a separate output directory from Vite's dist folder.

## One episode

```python
import gymnasium as gym
import journey_gym

with gym.make("Journey/Stockholm-v0", max_steps=256) as env:
    obs, info = env.reset(seed=23, options={"leg": 2, "traffic_seed": 123})
    while True:
        action = env.action_space.sample(mask=info["action_mask"].astype("int8"))
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    log = env.unwrapped.recording()
    assert env.unwrapped.replay(log)["reason"] == info["reason"]
```

The Gym seed initializes the generator used to choose a leg and traffic seed. Pass explicit reset options when reproducing a JS scenario. Defaults are leg 0 and a 10,000-tick cap. Arrival or contact terminates. The cap truncates unless a terminal event happens on the same tick.

## Observation and action contract

The observation is a flat float32 vector clipped to [-1, 1]. Distances use metres and speed uses m/s. Relative poses use the ego heading as the forward axis, with lateral coordinate perpendicular to it. See [the encoder](../journey_gym/env.py).

| Indices | Values and scaling |
| --- | --- |
| 0–5 | Speed / 35, lateral offset / 10, longitudinal and lateral acceleration / 6, posted limit / 35, remaining distance / 5500 |
| 6–35 | Five route samples at 0, 10, 25, 50 and 100 m. Each has forward / 100, lateral / 30, cosine and sine of relative heading, lanes / 5 and speed limit / 35. |
| 36–91 | Eight nearest actors ordered by distance then ID. Each has presence, pedestrian flag, relative pose as above and speed / 35. Pedestrian speed is unobserved and encoded as zero. Missing rows are zero. |
| 92–103 | Available actions, also returned as a boolean array in info |

The 12 discrete choices in `journey_gym.ACTIONS` select emergency braking, lane-tracking accelerations and two learned quintic proposals. See [motion IDs](episodes.md#motion-choices). Availability checks kinematics only. An unavailable in-range action falls back to coasting or braking with a penalty. An out-of-range action raises ValueError. Both learners mask unavailable logits during rollout, policy updates and prediction. The unmodified expert can choose from the full proposal set.

Reward per tick is half the signed station progress, minus 0.1 times excess speed in m/s, minus 0.005 times squared acceleration magnitude, and minus 0.5 for an invalid choice. Arrival adds 100 and collision subtracts 100. Timeouts have no extra penalty. Each component is in `info["rewards"]`. These coefficients are initial task choices.

## Compare algorithms

```sh
python -m journey_gym.train --algo both --steps 16384 --envs 4 --episodes 6 --eval-horizon 256 --expert --out runs/first
python -m journey_gym.train --evaluate-only --out runs/first --eval-seed 200000 --eval-horizon 512
```

Use a new directory for each run. Specify `--algo ppo` or `--algo spo` for one learner. Evaluation loads the saved models and uses deterministic predictions. The second command writes to a new subdirectory. Open a file such as `runs/first/ppo-0.json` in the viewer. The ZIP files are SB3 checkpoints and metrics.json holds the settings, timing and per-episode outcomes. Only load trusted model files.

Training draws starts from zero-based legs 0, 2, 4, 6, 8 and 10. Evaluation cycles through the other six starts with traffic seeds beginning at 100000. All starts share one Stockholm itinerary, so later road segments can overlap. Compare reward, contacts, distance, duration and RMS acceleration together. Use a longer evaluation horizon such as 10000 for arrival studies.

`journey_gym.vector.JourneyVecEnv` follows the [SB3 vector contract](https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html). Slots share one Node process by default. Use `--workers 2` or `JourneyVecEnv(4, workers=2)` to split slots across two persistent processes. Each receives one batch per step over local pipes and handles its slots sequentially. See [measurements and optional adapters](throughput.md). Resets use separate requests. Done slots reset immediately and the prior final observation is in `terminal_observation`. Call close when finished.

Both algorithms use the same masked MLP, 64 steps per slot per rollout, 64 samples per minibatch, four epochs, learning rate 0.0003, normalized advantages and SB3's GAE. Requested timesteps round up to a full rollout. The [SPO implementation](../journey_gym/spo.py) replaces PPO clipping with the paper's quadratic surrogate. For new-to-old action probability ratio r, advantage A and epsilon e, it minimizes the batch mean of `abs(A) * (r - 1)^2 / (2 * e) - r * A`. The default e is 0.2. The experiments here measure discrete driving decisions in Journey. The paper evaluates different benchmark tasks.

## Initial CPU run

The command above with 16,384 transitions per algorithm used training seed 23, four environments, six evaluation starts and a 256-step evaluation cap. The run used Python 3.12, SB3 2.9.2 and CPU PyTorch 2.16.0. These are short exploratory episodes of at most 25.6 seconds each, all on the same road network.

| Policy | Mean return | Mean distance (m) | Mean time (s) | Mean RMS acceleration (m/s²) | Collisions |
| --- | ---: | ---: | ---: | ---: | ---: |
| coast | 63.11 | 163.13 | 22.57 | 0.67 | 1/6 |
| expert | 125.76 | 255.61 | 25.60 | 1.08 | 0/6 |
| ppo | -44.00 | 134.04 | 13.58 | 1.58 | 6/6 |
| spo | -52.24 | 133.41 | 11.90 | 2.26 | 6/6 |

Both learned policies chose available actions throughout evaluation, yet both collided on every start. The expert reached the time cap on all six. No policy reached the destination during the short horizon. These results validate training and expose the need for better collision avoidance. They do not establish which algorithm performs better. Earlier exploratory runs used the same evaluation starts without logit masking, so fresh seeds and independent routes are needed for further comparisons.

A second evaluation reloaded the same models with traffic seeds 200000 through 200005. Both policies again collided six times in six starts. The mean returns were -34.78 for PPO and -49.84 for SPO. The coasting reference had one collision and a mean return of 79.55.

## Learner devices

Both journey_gym.train and native.train accept `--device cpu` (default), `--threads N` for PyTorch and `--minibatch N` for gradient updates. The minibatch must divide 64 times the environment count. Full Journey keeps one thread and 64 samples by default. See [Freeway-v2](freeway.md) for SIMD options and throughput measurements.

Experimental `--device cuda`, `--device xpu` and `--device directml` require compatible hardware, drivers and PyTorch packages. DirectML additionally imports torch-directml. Use a separate environment for each backend. Unavailable devices raise an error. Operator support and speed require verification on the target machine. These flags select the SB3 learner only. Simulation stays on CPU.
