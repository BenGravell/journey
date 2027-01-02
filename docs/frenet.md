# Legendre–Frenet planning

Journey-v0 is the common simulator for RLtools PPO, Gymnasium, SB3 PPO and SPO. Each action proposes five seconds of motion at 10 Hz. The simulator executes the first 100 ms and replans from the resulting position and velocity. Station follows a directed graph path. Lateral distance is positive left of its centreline.

## Controls

Each axis uses acceleration a(t) = Σ cᵢ Pᵢ(z), for Legendre degrees 0 through 3. With u = t / 5 and z = 2(u + k u(1 − u)) − 1, each axis has an independent monotone timing warp. C expands the polynomial and integrates twice analytically. A pure P₀ command preserves constant physical acceleration for any skew and braking stops at zero speed.

| Index | Control in the normalized ten-vector |
|---|---|
| 0 | Station P₀. Scale negative inputs by 6 and positive inputs by 3 m/s². Vans use 4.8 and 1.65. |
| 1–3 | Station P₁ through P₃, each scaled by 2 m/s² |
| 4 | Station skew k, scaled by 0.8 |
| 5 | Terminal lateral position across the legal travel side, −1 right to +1 left |
| 6 | Terminal lateral speed in m/s |
| 7–8 | Lateral P₂ and P₃ in m/s² |
| 9 | Lateral skew k, scaled by 0.8 |

Gym accepts finite values in [−1, 1]. SB3 clips policy actions to the Gymnasium bounds before stepping. The native RLtools adapter passes Gaussian samples and the kernel clips each component. The lateral solver chooses P₀ and P₁ to match terminal offset and speed. For width W, the car centre has a margin M = W/2 − 0.9 m. The legal interval is [−M, M] on one-way streets and [−M, 0] on two-way streets. Zero targets the midpoint of the terminal segment’s legal interval. The limits apply to the centre, so a car near the divider can still overlap opposing traffic.

The simulator checks station speed and acceleration at 20 Hz and lateral motion and clearance at 40 Hz. At each segment boundary it also checks the offset against both adjacent segments. It tries scales 1, ½, ¼ and 0 for station coefficients and, separately, for lateral targets and higher coefficients. The skews stay fixed. If no candidate fits, it continues the previous plan while samples remain and otherwise brakes. Lateral speed and acceleration limits are 2.5 m/s and 3 m/s². Station speed is capped at 32 m/s for cars and 23 for vans. These are sample checks. They do not prove continuous clearance or collision avoidance. Acceleration can change at replan boundaries.

## Observation

The 200 float32 inputs use zero-based offsets. Distances are in metres and rates in SI units.

| Indices | Values |
|---|---|
| 0–7 | Speed / 32, lateral offset / usable half-width, acceleration / 6, lateral speed / 2.5, lateral acceleration / 3, elapsed fraction, remaining distance / 2000 capped at 1, van flag |
| 8–11 | Distance to nearest occupied crossing or junction within 160 m / 160 at 0, 1, 3 and 5 seconds. One means none within range. |
| 12–71 | Six rows at 0, 10, 25, 50, 100 and 160 m ahead, clamped to route end. Each row gives forward and left coordinates of the road centre relative to ego / 200, heading cosine and sine relative to the current segment, signed right and left legal car-centre limits relative to the road centre / 16, class speed / 32, directional lane count / 3, one-way flag and (crossing + 2 × junction) / 3. |
| 72–199 | Four times (0, 1, 3, 5 s) × eight persistent vehicle slots × four fields. Presence, station relative to current ego / 500 clipped to ±1, signed speed / 32 and lateral position / 16. Negative speeds indicate oncoming traffic. Absent slots are zero. |

Forecasting copies the current traffic state and runs the reactive car-following model with ego maintaining its speed and offset. A different ego action can change the outcome. Crossing actors follow deterministic, node-seeded paths. No future policy commands enter the observation.

Each tick earns half the distance advanced in metres. The simulator subtracts 0.1 per m/s above the starting segment’s speed target, 0.005 times the sum of squared longitudinal and lateral accelerations, 0.1 per 3.4 m of absolute lateral displacement and 0.5 for an adjusted command. A low-speed penalty subtracts 0.15 × max(0, 1 − speed / 3) per tick. Arrival earns 100 and contact costs 100. Default episodes end after 600 ticks. Ten fixed evaluation starts are excluded from random training starts.

## Traffic and contact

Odd-numbered vehicle slots starting on two-way roads travel toward the ego on the opposite side. They leave the modeled route before entering a one-way segment. The eight slots retain their identities. Lane targets cycle every 80 ticks, with an early merge toward lane zero before a single-lane segment. The follower model considers leaders moving in the same direction and treats an active crossing as a stop point.

A node clock with a 120-tick cycle drives a pedestrian for 30 ticks and a cyclist for 13 ticks at mapped crossings, and a crossing car for 25 ticks at junctions. Each active actor moves across the street at a constant rate from one edge to the other. The simulator tests oriented rectangles in world coordinates after each step. The ego heading follows its velocity, with the road tangent used at rest. Cars use 4.6 × 1.8 m rectangles. Contact codes 1–3 identify crossing actors and 4–11 identify vehicle slots.

## File formats

The environment ID remains `Journey-v0`. Continuous recordings use top-level `format: 2` and 56 values per frame. The velocity fields in the eight car triples (indices 16–39) are signed. The offline viewer and `node native/verify.mjs` check the format, graph hash and every frame against the JavaScript reference and WebAssembly to an absolute tolerance of 10⁻⁶. SB3 saves ZIP policies for [point-to-point drives](training.md#point-to-point-drives). RLtools actors use the header `Journey-v0/2/200-64-64-10/relu`. Rebuild the simulator before loading a new actor. Earlier continuous recordings and actors use different control and traffic semantics. Use the [story episode API](episodes.md) for the separate JavaScript recording format.

## Capabilities still missing

The graph model uses straight segments with class speed targets. The story expert uses a smoothed reference, different road geometry, emergency-mode behavior and candidate scores. The matched coverage test isolates the motion model on a fixed-width equivalent of each opening road. It leaves out traffic interactions and changes in road geometry.

Crossing paths are scripted, and the graph task has no independent junction routing or priority negotiation. Vehicle contact is sampled at 10 Hz. Forecasts use a constant-speed ego assumption, and the eight traffic slots can leave the route without replacement. Stalling remains possible.

See the [Phase 12 results](phase12.md) for the held-out comparison, timing breakdown and expert coverage.
