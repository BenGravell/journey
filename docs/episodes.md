# Stockholm episodes

Import `createSimulation` and `replay` from `journey`. Each instance owns its episode. The interface is synchronous, headless and single-agent. It uses the default Stockholm itinerary. Interactive reroutes, custom trips and changes to ambulance mode during a drive remain viewer features.

## Lifecycle

- `createSimulation({ seed, leg, emergencyMode, maxSteps })` starts at tick zero. Defaults are 309, 0, false and 10000. The seed is an unsigned 32-bit integer, the leg is zero-based (0 through 11) and maxSteps is a positive safe integer.
- `reset()` repeats the last configuration. Passing an options object replaces that configuration and fills omitted fields with defaults. It returns the first observation.
- `observe()` returns an independent snapshot of the current decision point. Actor spawning happens once before the decision. Repeated reads do not advance time.
- `step('expert')` advances the story planner by 100 ms and returns `{ observation, action, terminated, truncated }`. The selected primitive ID is recorded for replay. The public step API accepts only `expert`. Use the [continuous simulator](training.md#gymnasium-and-stable-baselines3) to train policies.
- Collision or arrival terminates the episode. A step limit truncates it only when neither terminal event occurred. The observation’s reason is null, 'collision', 'arrival' or 'time-limit'. Reset before stepping a finished episode. Rewards belong to the downstream task.

## Policy inputs

Positions use metres in the local Stockholm map frame. Heading uses radians from positive x towards positive y. Speed is in m/s, acceleration in m/s² and time in seconds. Ego position is the rear axle. Station is distance along the route, lateral is signed displacement from its reference lane. The observation includes the posted speed limit, remaining distance, and route poses at 0, 10, 25, 50 and 100 m ahead, clamped to the destination.

Actors carry persistent episode-local IDs, kind and pose. Vehicles include speed and pedestrians include radius. These are simulator states, without sensor noise or occlusion. No forecasts, scheduled departures, expert scores or mutable road references are exposed. Collisions are reported as contact types.

## Recording and replay

`recording()` returns a detached JSON-compatible log, including configuration, concrete action IDs, engine compatibility version and SHA-256 digests of the scenario and learned dictionary. Checkpoints capture ego and actor poses, speed, IDs and end reason at tick zero, every 100 ticks and the final tick. Numeric pose values are rounded to thousandths. Recordings can stop mid-episode.

`replay(log, onFrame)` reconstructs the drive without invoking the expert, calls the optional synchronous callback with tick zero and each following snapshot, and returns the last observation. Incompatible versions, unavailable actions and checkpoint mismatches throw. Checkpoints detect sampled divergence and are not an authentication mechanism. Reproduce recordings with the same revision and runtime. Bump the engine compatibility number when transition or action semantics change. The data digest test checks that version identifiers match the bundled JSON.

Select **Open replay** in the standalone viewer and choose a recording JSON file. The worker reconstructs one frame at a time, checking the recorded checkpoints. The map shows time, the next action and the final outcome. You can pause, restart, pan and zoom. Route edits, ambulance changes and expert score overlays are unavailable during playback. Select **Live drive** to return to the planner.

## Reference drive

During extraction, the default seed 309 drive matched Journey a90f43a in station, x, y and speed on all 6,671 steps. It arrived at 5,497 m with zero speed. Replaying a JSON round trip verified 68 checkpoints and reproduced the final observation. To repeat the recording and replay check in this checkout, run the following as a Node ES module. Use `npm run test:traces` to compare the full drive, collision and reroute against the committed traces.

```js
import assert from 'node:assert/strict';
import { createSimulation, replay } from 'journey';

const env = createSimulation();
let result;
do {
  result = env.step('expert');
} while (!result.terminated && !result.truncated);
assert.equal(result.observation.reason, 'arrival');
const log = JSON.parse(JSON.stringify(env.recording()));
assert.deepEqual(replay(log), result.observation);
console.log(log.actions.length, log.checkpoints.length);
```
