# Journey as a standalone driving simulator

The [training guide](training.md) describes the current continuous simulator. The [episode API](episodes.md) covers the JavaScript story expert. This log records the original design and historical experiments, including the retired discrete tasks.

## Migration log

Journey owns the viewer, simulation, training code and atlas. Kinegami owns the story, exports the dictionary and pins an immutable Journey source archive with an npm integrity digest.

- [x] Extract the standalone drive, map, workers, tests and lightweight motion imports.
- [x] Switch the story to the package and remove its planner tree. The first pin was a90f43a.
- [x] Add external action control, replay, Gymnasium, PPO, SPO and throughput measurements.
- [x] Move map builders and tests, export viewer CSS, record full-drive and event traces, and automate package checks and tagged releases.
- [x] Prototype native batched simulation with PufferLib in Phase 7.
- [x] Extend the native task to reactive traffic, multiple seeds and lane changes in [Phase 8](#phase-8-reactive-traffic-and-lane-changes).

- [x] Benchmark CPU learner efficiency and driving quality in [Phase 9](#phase-9-cpu-training-and-policy-evaluation).
- [x] Run a native training curriculum across the [Stockholm atlas](#phase-10-stockholm-atlas).
- [x] Generate continuous Frenet trajectories in C and train with [RLtools PPO](training.md).

- [x] Replace the discrete training tasks and public action menu with a single continuous simulator, graph geometry, reactive forecasts and deterministic browser playback.
- [x] Use SB3 for Python training with [serial and parallel rollouts](training.md#gymnasium-and-stable-baselines3).

## Original design

The design notes below describe the initial proposal. The implementation log starts at [Phase 3](#phase-3-implementation).

Create one Journey repository with a playable standalone app, an embeddable viewer and a headless simulation library. Keep Kinegami as a consumer of pinned releases. Start by moving the working JavaScript and adding TypeScript at public boundaries. Keep React, Vite and the Pixi renderer. Give Python users a Gymnasium interface. If native training performance becomes a priority, target one Rust implementation built for both Python and the browser.

The first useful test of independence is whether someone can run a seeded drive, choose the next action and replay the result in the viewer without cloning Kinegami or downloading the story corpus.

## What goes where

| Owner | Contents | Boundary |
| --- | --- | --- |
| Kinegami | Chapters, narration, autoplay, fit and corpus figures, learning experiments | Pins Journey releases. Owns when the chapter runs and resets. |
| Journey motion library | Quintic axes, Frenet projection, learned trajectories, vehicle dimensions, sampling constants and dictionary reader | Small, synchronous imports for the cover, Frenet and dictionary figures. No React, workers, city data or engine startup. |
| Journey simulation | Fixed clock, seeded actors, route state, vehicle motion, contacts and events | Takes scenario data and a chosen action. No drawing or wall clock. |
| Journey expert | Candidate generation, scoring, emergency behavior and optional diagnostics | A policy that can drive, teach or be replaced. |
| Journey Stockholm pack | Map builders, road graph, corners, default itinerary, surface data and optional scenery | Version logical roads separately from appearance. Include source credits, provenance and checksums. |
| Journey viewer and app | Route editor, workers, playback, camera, inspector, sound and scoped styles | Same viewer in both hosts. Standalone app owns its own navigation and scenario controls. |
| Journey Python | Gymnasium environment, observations, rewards, SB3 training and evaluation | Imports no UI. Depends on a compatible simulation build and scenario. |

These are module boundaries. Initially publish just a lightweight motion package and a viewer distribution, plus the headless entry point for developers. Keep internal packages in one workspace and release compatible versions together.

### Dependencies that make a folder move incomplete

- [App.jsx](https://github.com/BenGravell/kinegami/blob/204f907eeed752d798b1d79ed1425046859ef931/web/src/App.jsx) already lazy-loads the viewer. [CoverTrajectories](https://github.com/BenGravell/kinegami/blob/204f907eeed752d798b1d79ed1425046859ef931/web/src/features/story/CoverTrajectories.jsx), [coverRoad](https://github.com/BenGravell/kinegami/blob/204f907eeed752d798b1d79ed1425046859ef931/web/src/features/story/coverRoad.js), [FrenetFigure](https://github.com/BenGravell/kinegami/blob/204f907eeed752d798b1d79ed1425046859ef931/web/src/features/story/FrenetFigure.jsx) and [RolloutDictionary](https://github.com/BenGravell/kinegami/blob/204f907eeed752d798b1d79ed1425046859ef931/web/src/features/rollout/RolloutDictionary.jsx) also import planner internals. Redirect those to explicit motion exports. Keep purely decorative cover styles locally.
- [mission.js](../src/features/planner/mission.js) constructs Stockholm at import time. Make scenario loading explicit. Move physical dimensions out of visualization. Audit the shared rollout, drawing helpers, gauge, theme and global CSS before deleting local files.
- [learn_terminal.py](https://github.com/BenGravell/kinegami/blob/204f907eeed752d798b1d79ed1425046859ef931/scripts/learn_terminal.py) writes into the planner tree. Keep learning in Kinegami and export a versioned dictionary fixture. Journey can adopt that artifact in a release. Pin its digest for both the figures and the expert. Update [the test](https://github.com/BenGravell/kinegami/blob/204f907eeed752d798b1d79ed1425046859ef931/tests/test_terminal.py), pre-push checks and experiment scripts to use declared inputs. Move the Stockholm builders with their data and replace hardcoded output paths.

## Keep Pages static

Preserve the current component contract. With a default React export the only chapter code change should be the import.

```jsx
const HighwayPlanner = lazy(() => import('journey/viewer'))

<HighwayPlanner
  key={playbackRun}
  running={playing && !showHighwayAbout}
  guideTitle={showHighwayAbout ? chapter.title : null}
  onCloseGuide={() => setShowHighwayAbout(false)}
/>
```

Use React as a peer dependency. Scope viewer CSS and let the host supply theme tokens. Unmount stops both workers, animation, audio and event listeners. Keep guide prose replaceable by the host if the two editions diverge.

The [original Kinegami Vite build](https://github.com/BenGravell/kinegami/blob/204f907eeed752d798b1d79ed1425046859ef931/web/vite.config.js) uses a relative base, disables publicDir and collects emitted assets for the [service worker](https://github.com/BenGravell/kinegami/blob/204f907eeed752d798b1d79ed1425046859ef931/web/src/serviceWorker.js). A separate copy after build would miss that inventory. The atlas alone contains 603 files totaling 206,618,682 bytes on disk, about 197 MiB. This is not initial network traffic.

Have Journey build workers and a URL manifest in its own CI. Provide one Vite plugin alongside the viewer to serve the pinned pack in development and emit it under assets/ before cache inventory in production. Resolve worker and tile URLs relative to the emitted manifest. Keep content hashes and the numbered tile naming convention used for cache eviction. Fetch visible scenery on demand. Verify [Vite worker handling](https://vite.dev/guide/features.html#web-workers) against a packed release, including development dependency optimization. Avoid requiring the host to transform dependency-internal glob imports.

Use an immutable release archive with a verified digest for large scenery. Cache it by digest in CI. The story deploy still uploads just web/dist through [Pages](https://github.com/BenGravell/kinegami/blob/204f907eeed752d798b1d79ed1425046859ef931/.github/workflows/pages.yml). A story build needs no sibling checkout, live simulator service, Rust toolchain or floating latest URL. A release upgrade is a dependency and asset lock change. Keep the prior lock for rollback.

If independent hosting later becomes essential, a versioned iframe can isolate CSS and build systems. It adds a message protocol for readiness, pause, reset and guide events, plus focus, fullscreen and cache handling. A custom element is useful if a second non-React host appears. Neither is needed for the current host.

## Make the expert optional

[stepHighway](../src/features/planner/roadPlanner.js) calls planHighway and applies sample 1 of the winner, including its world pose, heading, speed and quintic state. Sending back the reported acceleration alone would lose information. [mission.worker.js](../src/features/planner/mission.worker.js) also advances on initialization and assigns actor IDs. Move stable IDs into the simulation and expose tick zero on reset. Keep the existing first-frame convention in the viewer adapter.

1. Prepare the tick once, including actor spawning and junction updates. Preserve current ordering. Expose only observable state to the agent.
2. Let the expert or an external policy select a motion primitive. Initially use the existing candidate generator with stable semantic IDs and a validity mask. Include special maneuvers and a defined fallback. Never use the rank after scoring as the action ID. Check that the expert winner can be represented across all supported scenarios.
3. Advance the selected motion by 0.1 seconds, update traffic, check collisions and emit events. Skip expert scoring and visualization payloads when training. Keep prediction data needed for dynamics separate from optional overlays.
4. Record scenario and dictionary hashes, engine version, seed, action stream and periodic state checkpoints. The viewer can then show a failed episode, compare the expert on the same seed and inspect the first disagreement. For durable playback across engine changes, save poses as well.

### First Gymnasium task

Start with a single ego car and scripted traffic. A fixed-size observation can contain ego speed and lateral error, sampled route curvature and limits, nearby actors in ego coordinates with presence masks, and a primitive mask. Document units, ordering, clipping, invalid actions and tie-breaking. Exclude future scripted behavior and expert scores. For a separate continuous-control task, define and validate a vehicle integrator first.

Use seeded reset and the [Gymnasium step contract](https://gymnasium.farama.org/api/env/). End on arrival or collision, truncate at a time limit and report the reason. Start with route progress, arrival and collision terms. Report success, collisions by type, comfort and time independently of reward. Evaluate on held-out routes and traffic seeds. Keep rewards out of the engine.

For a prototype, one persistent Node process can serve a batch of environments over local pipes. Measure serialization and startup separately. For public Python distribution prefer wheels with no Node dependency. Use contiguous arrays, one call per batch, shared read-only maps and independent random streams. Specify [vector reset behavior](https://gymnasium.farama.org/api/vector/) and test terminal observations.

## Language choices

| Approach | What it buys | What would justify it |
| --- | --- | --- |
| JavaScript with incremental TypeScript | Preserves current behavior and web tooling. Typed actions, snapshots and manifests can land first. | Default extraction. Node is an extra runtime for Python users. |
| Rust core, TypeScript viewer, Python tasks | One transition implementation via [wasm-bindgen](https://github.com/wasm-bindgen/wasm-bindgen) and PyO3 with [maturin](https://www.maturin.rs/). [Rapier](https://github.com/dimforge/rapier) illustrates separating Rust simulation from TypeScript bindings. | Choose for self-contained wheels or measured CPU bottlenecks. Budget for wheel CI, Wasm startup and numerical parity. Keep one world inside the worker and cross the boundary once per tick. |
| Python and JAX | [Waymax](https://github.com/waymo-research/waymax) is a useful model for array-based driving research. | Choose if accelerator training dominates and a replay-only browser or a second implementation is acceptable. |
| C++ and GPU simulation | [GPUDrive](https://github.com/Emerge-Lab/gpudrive) demonstrates parallel multi-agent worlds with Madrona. | Consider for large-scale multi-agent workloads. A GPU-specific backend adds substantial work to keep interactive Pages behavior aligned. |

Avoid maintaining two production implementations of the same dynamics. If moving to Rust, compare against frozen JS traces, port one complete scenario through both bindings and retire the old path after parity. Keep small story math imports synchronous.

## Evidence and rollout

Local Node v24.22.3, two sequential runs in one process, seed 23, Stockholm leg 0. Each timed 500 calls to stepMission after initialization with expert planning and no rendering. They took 18.775 and 17.552 seconds, or 26.6 and 28.5 ticks/s. Both ended at 798.9977145083391 m after 50 simulated seconds with no collision at the final tick. This short sample establishes neither full trajectory equality nor RL throughput.

1. **Freeze behavior in place.** Capture tick-zero and per-tick traces for the default drive, reroutes, emergency mode and collision cases. Use the [historical playback profile](stockholm-playback.md) as context. Require matching event order and action choices, with explicit tolerances for pose and speed.
2. **Prove the package boundary.** Install packed artifacts into a clean story checkout. Test under a nested Pages path, with no atlas traffic on opening chapters. Check both workers, mobile input, guide pause, restart, route edits, cache upgrade and rollback. Then transfer ownership to the new repository.
3. **Prove external control.** Replay expert actions through the public API, run Gymnasium's environment checker and play back one failed policy episode in the standalone viewer. Verify interleaved environments cannot influence one another.
4. **Decide on native work.** Compare expert, unscored primitive selection and agent stepping at batches of 1, 16 and 128. Report steps/s, memory, reset latency and time in Python transport. For example, 10 million transitions in one hour requires about 2,778 aggregate steps/s before learner overhead. Set the actual training budget before funding a port.


## Phase 3 implementation

Phase 3 introduced external motion selection and checkpointed replay. The current [headless episode API](episodes.md) accepts expert actions and replays recorded motion IDs. The mission simulation owns actor IDs. The browser worker still advances on its first request and can hold a completed mission for display. Headless episodes expose tick zero and stop on arrival, collision or truncation.

## Phase 4 implementation

Phase 4 added Gymnasium, Stable-Baselines3 PPO and SPO, and replay in the standalone viewer. The Python package ran the JavaScript simulator in a persistent Node process. The [current training path](training.md) uses the C simulator.


## Phase 5 implementation

Sparse policy actions skipped unrelated candidate paths. One and two Node workers produced identical evaluation logs after a traffic isolation fix. The [throughput report](throughput.md#phase-5-discrete-benchmarks) preserves those measurements.

## Phase 6 repository independence

Use `journey/viewer.css` alongside the viewer. Vite resolves worker modules and tile URLs directly. The story keeps its service worker and chapter controls. The optional [atlas builders](stockholm-nvdb.md#rebuild) need only this checkout and their data sources.

**Bundle investigation.** The baseline production build emitted 5,364,469 bytes for the standalone entry and 4,428,055 and 4,390,933 bytes for the mission and route workers. All three embed the same corner patches, nodes and crossings through static cityMap imports. Those three arrays account for about 3.2 MB per bundle before compression. The story loads the viewer lazily. Preserve synchronous Node imports and the independent workers for this release. A future optimization could give all three browser contexts one content-addressed map URL and measure startup, offline cache upgrades and memory before changing the loader.

**Behavior checks.** Run `npm run test:traces` with Node 24. The baseline at d583d22 covers the full 6,671-tick default drive, a 50-tick acceleration collision and a 100-tick reroute with emergency mode switched on and off. Rows start at tick zero and contain the selected motion ID, event, ordered contact types, x, y, heading and speed. Actions and events match exactly. Tolerances are 0.0001 m, 0.0001 m/s and 0.000001 rad. Only regenerate with `node scripts/traces.mjs --record` after reviewing intentional behavior changes. The [native checks](training.md#checks) cover the continuous simulator separately.

**Release procedure.** CI runs simulator, trace, browser, Python and atlas tests. It builds the continuous C and WebAssembly simulators and runs a short RLtools training and replay check. It checks public exports and compares the dictionary against Kinegami main. Locally run `node scripts/check-story.mjs ../kinegami/web/src/features/rollout/terminalStates.json` or pass any exported fixture path. After updating the package version and lockfile, push a matching v-prefixed version tag to publish a GitHub source release automatically after verification. Kinegami pins the full commit SHA with npm's lockfile integrity check. Rebuild and test the story before deploying. Restore the previous package manifest, lockfile and matching stylesheet import together for rollback.

## Phase 7 native batched simulation

Phase 7 tested native batching with PufferLib 5.

Start with one seeded Stockholm leg, a contiguous CPU batch and the PufferLib native environment interface. Compare against frozen JS traces before adding CUDA or replacing any production logic. Keep the existing browser build and recording format working. Require a recorded policy episode to replay in the viewer, verify event and motion selection parity, and benchmark end-to-end learner speed and peak memory at matched world counts. Evaluate one shared kernel for Python and browser WASM before committing to a port. See the [Phase 7 results](native.md).


### Phase 7 implementation

The [native prototype and results](native.md) cover the opening five seconds of leg 0 with six lane-centre acceleration actions, one scripted lead car and a fixed seed. A single C kernel supports the upstream PufferLib CPU evaluator, SB3 batches and a browser WebAssembly parity probe. Training exports ordinary Journey recordings. The full browser simulator stays in JavaScript. Broader traffic parity and GPU training remain open.

## Phase 8 reactive traffic and lane changes

**CPU-first training.** Prioritize SIMD and AVX on ordinary CPUs. Keep a portable scalar path, dispatch only to supported instructions, and compare scalar, AVX2 and AVX-512 for correctness and speed. Use PyTorch's CPU kernels for the learner. Measure minibatch size, thread count and batch width on this laptop. Choose defaults from end-to-end results and report any change in update frequency. Keep GPU training experimental behind explicit device flags that pass through to the existing frameworks. Do not add a custom CUDA simulator or require GPU libraries.

Expand the [Phase 7 PufferLib CPU prototype](native.md) in stages. Keep the existing five-second seed 23 scenario as a regression case and the JavaScript simulator as the reference for each new scenario. Preserve the browser deployment and recording format throughout.

1. **Make traffic reactive.** Replace the recorded lead trajectory with per-world vehicle state and the reference traffic update rules. Start in one lane. Test closing gaps, braking, stopping and resuming. Add a case where changing the ego action changes another vehicle's behavior. Compare actor IDs, poses and speeds at every tick.
2. **Vary seeds and episode length.** Give each world an independent, reproducible traffic seed. Fix disjoint training and evaluation seed lists before training. Check that reordering a batch or resetting one world leaves other trajectories unchanged. Extend the exported road and validate lookahead bounds before lengthening episodes beyond 50 ticks.
3. **Add lane changes.** Introduce adjacent-lane traffic and map lateral choices to Journey motion IDs. Expose neighboring vehicles and feasible actions to the policy. Test successful changes, occupied target lanes, road edges and collisions. Version the new observation and action spaces so incompatible checkpoints fail clearly.
4. **Evaluate driving and throughput.** Repeat matched CPU PPO and SPO runs across batch sizes. Report contact rates, progress, comfort, invalid choices and termination reasons on held-out seeds. Separate simulation time, observation and buffer handling, policy inference and learner updates. Record end-to-end steps/s and peak memory alongside simulation-only throughput.

### Acceptance and GPU decision

For each stage, replay the same action sequences in native C and JavaScript. Require matching action masks, selected IDs, ordered contacts and termination ticks. Compare per-tick poses and reward components using documented tolerances. Run the WebAssembly parity check and open a recorded held-out policy drive in the production viewer. Preserve the existing collision and timeout tests.

Keep CPU as the default. Allow explicit experimental accelerator selection without silently falling back to CPU. Use the measured time breakdown to choose the next optimization. If inference or updates dominate, benchmark learner acceleration first. Consider GPU simulation only if the expanded CPU simulator limits end-to-end throughput and a matched benchmark justifies the added complexity.

### Phase 8 implementation

[Freeway-v2 results](freeway.md) cover six seconds of reactive through traffic with two ego lane targets, eight training seeds and four held-out seeds. The native CPU path and the test-only browser WASM share the transition code. The deployed viewer consumes ordinary Journey logs. The full route and scheduled NPC lane changes remain outside the experiment.

Learner updates and inference accounted for about 86% of the 128-world PPO run. Next, compare learner settings at equal optimizer budgets and repeat the driving evaluation across training seeds. Keep accelerator testing opt-in on compatible hosts.

At 128 worlds, PPO reached 29,633 steps/s and SPO reached 25,850. PPO collided on two of four held-out drives and SPO on none. Each algorithm used one training seed. This sample is too small to rank the policies. Scalar, AVX2 and AVX-512 produced identical test trajectories, with no consistent SIMD speedup. CUDA, XPU and DirectML remain experimental and unverified.

## Phase 9 CPU training and policy evaluation

Determine whether faster training produces better driving within a fixed CPU time budget. Keep Freeway-v2 and its evaluation seeds unchanged for direct comparison.

1. Repeat the 16- and 128-world PPO and SPO baselines with at least three training seeds. Record hardware, software versions, thread counts, SIMD mode, rollout size, minibatch size, epochs and actual optimizer updates.
2. Profile policy inference and updates first. Compare thread counts and minibatches at equal transition budgets and separately at equal optimizer update counts. Measure time to reach the same held-out performance and include runs that never reach it.
3. Report median and spread for throughput, memory, collisions, progress, comfort, invalid choices and termination reasons. Compare against a simple coasting policy. Preserve representative successes and failures as viewer recordings.
4. Keep CPU as the default. Run optional framework device comparisons only on compatible hosts. Retain the scalar fallback and the JavaScript, WASM and production viewer replay checks.

**Acceptance.** Publish reproducible commands and per-seed results. Change the defaults only if a repeatable speed gain preserves held-out safety, progress and comfort. Document inconclusive comparisons and retain the baseline when results vary across seeds.

### Phase 9 results

[Matched experiments](stockholm-training.md) ran alongside Phase 10. Forty-two training runs covered three seeds, two tasks and both learners. At 128 worlds and four threads, median PPO throughput was 25,184 steps/s on Freeway-v2 and 28,676 on Stockholm-v1. The city learner spent about 71% of training time updating weights. Driving quality was inconsistent, so keep the existing defaults. The [per-seed results](stockholm-training.csv) include actual optimizer counts and time to the first qualifying checkpoint.

## Phase 10 Stockholm atlas

Stockholm-v1 uses the complete directed atlas, legal turns, point-to-point routing, traffic following and scheduled lane changes. It supports seeded 60-second trips, longer custom itineraries, car and van acceleration profiles and a separate offline replay viewer. Native, JS and WASM replay agreed on 187 recordings. This is a route-following approximation. Timed crossing occupancy models pedestrians, cyclists and cross traffic. Independent crossing agents, road-specific roundabout priority and full production simulator physics remain open.

The exhaustive check stepped all 110,509 directed starts. PPO trained on all 110,501 non-held-out starts and continued for another 1,048,576 transitions. It still collided on six of eight held-out routes. Reaching a location during training does not mean the policy learned to drive it.

### Next experiments

Keep the held-out trips fixed. Add advance warning of crossing occupancy, test collision-avoidance rewards against coasting and the privileged preview controller, and record safety and progress by road type. Repeat the curriculum across seeds before recommending a learned driver. Expand intersections and merging with independent agents while keeping the graph version and parity checks explicit.

## Phase 11 continuous trajectory planning

[Frenet-v1](https://github.com/BenGravell/journey/blob/fbf039970f4225a0bb81fa8a4d67176f2fb3a943/docs/frenet.md) connected RLtools PPO to a C11 pair of longitudinal and lateral quintics. The four-dimensional actor replanned at 10 Hz. A C++ adapter handled the RLtools interface and actor persistence. The offline viewer checked both the JavaScript trajectory equations and the C kernel compiled to WASM.

Three CPU runs reached a median 11,012 training transitions/s. The policies collided on 22 of 30 evaluation drives.

## Phase 12 continuous-only development

Phase 12 kept the environment ID `Journey-v0` across changes to planning, observations and rewards. Track any file format revisions separately. See the [gap analysis](frenet.md#capabilities-still-missing) for the differences from the previous environments. The story still owns its interactive expert experience through Journey's viewer and motion exports.

1. Address stalling first. Compare held-out progress, time stopped, collisions, arrival, reward and projection rates against coast and braking. Repeat across seeds before promoting a policy.
2. Model opposing traffic and legal travel direction, then add oriented collision checks, explicit crossing actors and denser boundary sampling. Measure coverage against the expert on matched situations.
3. Profile forecast cost and learner latency separately. Restore native parallel evaluation and curriculum sweeps for the continuous model. Keep the CPU path primary and optional accelerators isolated to backend settings.

### Phase 12 results

[Phase 12](phase12.md) added a low-speed cost, legal lateral targets, opposing traffic, moving crossing actors, oriented contact and denser boundary checks. The CPU sweep evaluated twelve policies on 30 matched cases each. Stopped time varied across training seeds, and the low-speed cost reduced arrivals on both curricula. No policy was promoted. The [continuous contract](frenet.md) describes the revised recording and checkpoint formats. The [throughput report](throughput.md) covers SB3 and RLtools on the same simulator.
