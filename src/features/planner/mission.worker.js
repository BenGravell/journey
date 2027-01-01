import { redirectMission, startMission, stepMission } from './mission.js';
import { missionFrame } from './missionFrame.js';
import { setEmergencyMode } from './roadPlanner.js';

import { replayFrames } from '../../episode.js';

let state, frames;
self.onmessage = ({ data }) => {
  if (data?.recording || frames) {
    try {
      if (data?.recording) {
        frames = replayFrames(data.recording);
        frames.next(); // The host already has tick zero.
      }
      const { value, done } = frames.next();
      if (!done) self.postMessage({ ...value, car: value.ego, distance: value.ego.station });
    } catch (error) {
      self.postMessage({ replayError: error.message });
    }
    return;
  }
  if (data?.update) {
    state = redirectMission(state, data.update);
    return;
  }
  if (data?.mission) {
    state = startMission(data.leg, data.mission, data.trip, data.seed);
  }
  if (data) {
    setEmergencyMode(state.ego, state.road, data.emergencyMode);
    if (!data.mission) return;
  }
  const start = performance.now();
  state = stepMission(state);
  // The frame requests the remaining candidate scores and rollouts.
  const frame = missionFrame(state);
  const stepMs = performance.now() - start;
  self.postMessage({ ...frame, stepMs }, frame.plan ? [frame.plan.coordinates.buffer] : []);
};
