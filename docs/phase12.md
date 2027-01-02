# Phase 12 results

Journey-v0 now uses a low-speed cost that fades to zero at 3 m/s. Training with this cost increased mean progress on the full-length curriculum, but the improvement varied by seed. The two curricula produced fewer arrivals with the cost enabled. No policy was promoted.

## Matched evaluation

Each RLtools PPO run used 65,536 CPU transitions, 128 worlds and eight 64-step rollouts per world. Training seeds were 23, 24 and 25. For the shorter curriculum, new episodes switched from 200 to 600 ticks after four rollouts. All policies used the default 600-tick horizon and 0.15 cost during evaluation. Coasting uses ten zero controls. Braking sets the first control to −1 and the rest to zero.

Each policy saw ten held-out starts under three traffic seed blocks beginning at 1001, 2001 and 3001. The seed within a block increases by one per start. Stopped time counts ticks below 0.5 m/s. Projection counts commands scaled, continued or replaced by the planner. Progress, stopped time, reward and projection are means per drive. Collision and arrival are counts. The remaining drives timed out.

| Policy | Training cost | Drives | Progress (m) | Stopped (s) | Reward | Projection | Collisions | Arrivals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Coast | — | 30 | 143.2 | 0.0 | 14.4 | 0.1% | 22 | 5 |
| Brake | — | 30 | 3.9 | 21.6 | −112.6 | 0.0% | 24 | 0 |
| PPO 200 → 600 | 0 | 90 | 57.4 | 11.3 | −64.3 | 2.2% | 69 | 5 |
| PPO 200 → 600 | 0.15 | 90 | 57.7 | 11.1 | −66.4 | 1.1% | 70 | 4 |
| PPO 600 | 0 | 90 | 56.8 | 15.0 | −60.9 | 3.3% | 61 | 6 |
| PPO 600 | 0.15 | 90 | 70.2 | 16.0 | −60.9 | 2.1% | 61 | 1 |

Under the 600-tick curriculum, seed 23 gained 48.8 m of mean progress and spent 7.2 fewer seconds stopped. Seed 24 lost 8.6 m and spent 10.1 more seconds stopped. Seed 25 spent no time stopped under either reward and collided on 29 of 30 drives in both cases. Braking can leave a stationary car in a crossing actor’s path.

## CPU profile

The median training rate was 4,374 transitions/s across twelve runs. Median wall time was 14.98 s per run. Forecasting took 1.40 s (9.4%), simulation and resets took 0.54 s, and the remaining observation work took 0.02 s. The learner and runner accounted for 13.03 s (86.7%). This residual includes inference, updates, buffer handling and timing overhead. Compilation and evaluation are excluded.

## Expert coverage

The opening decision from each of the twelve story legs supplied a five-second trajectory. The probe projects its 51 samples into the story spline’s station and lateral coordinates. It uses the same initial position and velocity on a straight road with the nominal width of the opening travel lanes. For each axis it fits Legendre coefficients at nine timing skews. It clips the ten controls to their bounds and runs all 81 combinations through the native planner.

All twelve cases had a feasible candidate within 0.25 m at every sample. The largest error among the best candidates was 0.0115 m. The largest first-step error was 0.0021 m. These errors measure distance in the two trajectory coordinates. The experiment covers the opening motions only, with a fixed-width road and no traffic. It measures the planner’s ability to fit a known trajectory.

## Reproduction

Run the [training commands](training.md#matched-evaluation-and-curricula) after building the simulator. The sweep writes timing output in each policy’s `training.json` and individual drive results in `runs/phase12/comparison.json`. The coverage script prints the selected controls and errors for each leg.
