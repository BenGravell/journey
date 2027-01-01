# Legendre–Frenet planning

Journey-v0 is the common simulator for RLtools PPO, Gymnasium, SB3 PPO and SPO. Each action proposes five seconds of motion at 10 Hz. The simulator executes the first 100 ms and replans from the resulting position and velocity. Station follows a directed graph path. Lateral distance is positive left of its centreline.

## Controls

Each axis uses acceleration a(t) = Σ cᵢ Pᵢ(z), for Legendre degrees 0 through 3. With u = t / 5 and z = 2(u + k u(1 − u)) − 1, each axis has an independent monotone timing warp. C expands the polynomial and integrates twice analytically. A pure P₀ command preserves constant physical acceleration for any skew and braking stops at zero speed.

| Index | Control in the normalized ten-vector |
|---|---|
| 0 | Station P₀. Scale negative inputs by 6 and positive inputs by 3 m/s². Vans use 4.8 and 1.65. |
| 1–3 | Station P₁ through P₃, each scaled by 2 m/s² |
| 4 | Station skew k, scaled by 0.8 |
| 5 | Terminal lateral position across the road, −1 right to +1 left |
| 6 | Terminal lateral speed in m/s |
| 7–8 | Lateral P₂ and P₃ in m/s² |
| 9 | Lateral skew k, scaled by 0.8 |

Gym accepts finite values in [−1, 1]. The native RLtools adapter passes Gaussian samples and the kernel clips each component. The lateral solver chooses P₀ and P₁ to match terminal offset and speed. Offset scales with the terminal segment's usable half-width, half the mapped or estimated street width minus 0.9 m for the car. Two-way streets include both directions. Zero targets the centreline.

The simulator checks sampled speed, acceleration and pavement clearance. It tries scales 1, ½, ¼ and 0, continues a previously feasible tail when available and otherwise brakes. Lateral speed and acceleration limits are 2.5 m/s and 3 m/s². Station speed is capped at 32 m/s for cars and 23 for vans. These are sample checks. They do not prove continuous clearance or collision avoidance. Acceleration can change at replan boundaries.

## Observation

The 200 float32 inputs use zero-based offsets. Distances are in metres and rates in SI units.

| Indices | Values |
|---|---|
| 0–7 | Speed / 32, lateral offset / usable half-width, acceleration / 6, lateral speed / 2.5, lateral acceleration / 3, elapsed fraction, remaining distance / 2000 capped at 1, van flag |
| 8–11 | Distance to nearest occupied crossing or junction within 160 m / 160 at 0, 1, 3 and 5 seconds. One means none within range. |
| 12–71 | Six rows at 0, 10, 25, 50, 100 and 160 m ahead, clamped to route end. Each row gives forward and left coordinates of the road centre relative to ego / 200, heading cosine and sine relative to the current segment, signed right and left car-centre limits relative to the road centre / 16, class speed / 32, directional lane count / 3, one-way flag and (crossing + 2 × junction) / 3. |
| 72–199 | Four times (0, 1, 3, 5 s) × eight persistent vehicle slots × four fields. Presence, station relative to current ego / 500 clipped to ±1, speed / 32 and lateral position / 16. Absent slots are zero. |

Forecasting copies the current traffic state and runs the reactive car-following model with ego maintaining its speed and offset. A different ego action can change the outcome. Crossing occupancy uses scheduled phases. No future policy commands enter the observation.

Reward is half the distance advanced, less penalties for overspeed, longitudinal and lateral acceleration, sideways motion and adjusted commands. Arrival earns 100 and contact costs 100. Default episodes end after 600 ticks. Ten fixed evaluation starts are excluded from random training starts.

## Capabilities still missing

- The story expert evaluates a richer road and actor model across twelve story legs. The graph task lacks explicit oncoming vehicles, individual pedestrian and cyclist trajectories, emergency-mode behavior, expert scores and matched expert demonstrations. Crossing windows approximate occupancy. The full pavement target can enter opposing lanes without facing opposing traffic.
- Freeway used oriented vehicle collision checks. The graph uses station and lateral separation. Sparse geometry can miss narrow features. The class speed target is an approximation. There is no explicit wrong-way penalty.
- Constant hard braking is representable again. Exact coverage of every expert primitive and equality of policy performance remain unverified. The learner can stall to avoid the collision cost.
- The old native PufferLib evaluator, parallel JavaScript workers, preview controller, automated curricula and parameter sweeps were tied to removed tasks. Continuous Python buffer adapters remain. Rebuild throughput and scenario comparisons on this task before comparing learning speed.
- Prior policies, observation layouts and training replays are incompatible. Kinegami uses the separate story planner, dictionary, CSS and viewer.

## First CPU check

A seed-23 run of 65,536 transitions took 21.98 seconds of training (about 2,982 transitions/s). It reproduced all ten evaluation recordings after actor reload and in WebAssembly. Nine timed out, one collided and none arrived. This single run is a correctness check. It does not establish a driving-quality improvement.
