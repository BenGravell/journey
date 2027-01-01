import { redirectMission, startMission, stepMission } from './mission.js';
import { missionFrame } from './missionFrame.js';
import { setEmergencyMode } from './roadPlanner.js';

let state;
self.onmessage = ({ data }) => {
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
