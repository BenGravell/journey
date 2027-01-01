import {
  startMission,
  prepareMission,
  advanceMission,
  stockholmRoute,
  worldPose,
} from './features/planner/mission.js';
import { motionChoices, setEmergencyMode, trafficPose } from './features/planner/roadPlanner.js';
import { pedestrianPose } from './features/planner/destinationActors.js';
import { sampleRate } from './features/planner/quinticPlanner.js';
import version from './replayVersion.json' with { type: 'json' };

const checkpointInterval = 100;

function configuration(options = {}) {
  if (!options || typeof options !== 'object' || Array.isArray(options))
    throw new TypeError('Expected simulation options');
  for (const key of Object.keys(options)) {
    if (!['seed', 'leg', 'emergencyMode', 'maxSteps'].includes(key))
      throw new TypeError('Unknown option: ' + key);
  }
  const { seed = 309, leg = 0, emergencyMode = false, maxSteps = 10000 } = options;
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff)
    throw new RangeError('Expected a uint32 seed');
  if (!Number.isInteger(leg) || leg < 0 || leg >= stockholmRoute.legs.length)
    throw new RangeError('Invalid Stockholm leg');
  if (!Number.isSafeInteger(maxSteps) || maxSteps < 1) throw new RangeError('Invalid maxSteps');
  if (typeof emergencyMode !== 'boolean') throw new TypeError('Expected boolean emergencyMode');
  return { seed, leg, emergencyMode, maxSteps };
}

// Policy inputs are detached from internal tracks, planned paths and actor schedules.
function observation(state, tick, reason) {
  const { ego, road, traffic, pedestrians, time } = state;
  const actors = traffic.map((car) => {
    const pose = trafficPose(car, road);
    const { x, y, heading } = pose.world ?? worldPose(road, pose.x, pose.y, pose.heading);
    return { id: car.id, kind: 'vehicle', x, y, heading, speed: car.speed };
  });
  for (const p of pedestrians) {
    actors.push({ id: p.id, kind: 'pedestrian', ...pedestrianPose(p, time), radius: p.radius });
  }
  return {
    tick,
    time: tick / sampleRate,
    reason,
    ego: {
      x: ego.x,
      y: ego.y,
      heading: ego.heading,
      speed: ego.speed,
      station: ego.station,
      lateral: ego.lateral,
      longitudinalAcceleration: ego.longitudinalAcceleration ?? 0,
      lateralAcceleration: ego.lateralAcceleration ?? 0,
      emergencyMode: !!ego.emergencyMode,
    },
    remaining: road.length - ego.station,
    speedLimit: road.limitAt(ego.station),
    route: [0, 10, 25, 50, 100].map((ahead) => {
      const station = Math.min(road.length, ego.station + ahead);
      const { lanes } = road.samples[Math.round(station)];
      return { ...worldPose(road, station), station, lanes, speedLimit: road.limitAt(station) };
    }),
    actors,
    collisions: (state.collisions ?? []).map((contact) => contact.type),
  };
}

function checkpoint({ tick, ego, reason, actors }) {
  // Millimetre precision keeps the log portable across JSON round trips.
  const pose = ({ x, y, heading, speed }) =>
    [x, y, heading, speed ?? 0].map((v) => Math.round(v * 1000));
  return {
    tick,
    reason,
    ego: pose(ego),
    actors: actors.map((actor) => [actor.id, ...pose(actor)]),
  };
}

export function createSimulation(options) {
  const paths = new Map();
  let config, state, reason, history, checkpoints, choices, menu;

  function reset(next = config) {
    config = configuration(next);
    const initial = startMission(config.leg, 'stockholm', undefined, config.seed);
    setEmergencyMode(initial.ego, initial.road, config.emergencyMode);
    state = prepareMission(initial);
    paths.clear();
    choices = menu = undefined;
    reason = null;
    history = [];
    const first = observe();
    checkpoints = [checkpoint(first)];
    return first;
  }

  function observe() {
    return observation(state, history.length, reason);
  }

  function proposals() {
    return (choices ??= motionChoices(state));
  }

  // This is the sparse kinematic mask. Traffic and pavement costs are expert-only.
  function actions() {
    if (reason) return [];
    if (menu) return structuredClone(menu);
    const result = [];
    for (const { id, path } of proposals()) {
      const candidate = path();
      if (!candidate) continue;
      result.push({
        id,
        lane: candidate.lane,
        targetLateral: candidate.terminal?.lateral ?? null,
        endSpeed: candidate.rollout.speeds.at(-1),
        acceleration: candidate.constantAcceleration ?? null,
        skew: candidate.skew ?? null,
      });
    }
    menu = result;
    return structuredClone(menu);
  }

  // The mask and step normally request the same path within one tick.
  function resolve(ids) {
    const missing = new Set(ids.filter((id) => typeof id === 'string' && !paths.has(id)));
    if (!missing.size) return;
    for (const id of missing) paths.set(id, null);
    for (const { id, path } of motionChoices(state, missing)) paths.set(id, path());
  }

  function actionMask(ids) {
    if (reason) return ids.map(() => false);
    resolve(ids);
    return ids.map((id) => Boolean(paths.get(id)));
  }

  function step(action) {
    if (reason) throw new Error('Episode ended. Call reset() before stepping.');
    let selected;
    if (action !== 'expert') {
      resolve([action]);
      selected = paths.get(action);
      if (!selected) throw new RangeError('Unknown or unavailable action');
    }
    const next = advanceMission(state, selected);
    const id = selected ? action : next.plan.best.id;
    history.push(id);
    // Drop the lazy score closures before preparing the next observation.
    delete next.plan;
    paths.clear();
    choices = menu = undefined;
    const terminated = next.collision || next.complete;
    const truncated = !terminated && history.length >= config.maxSteps;
    reason = next.collision
      ? 'collision'
      : next.complete
        ? 'arrival'
        : truncated
          ? 'time-limit'
          : null;
    state = reason ? next : prepareMission(next);
    const observation = observe();
    if (history.length % checkpointInterval === 0) checkpoints.push(checkpoint(observation));
    return { observation, action: id, terminated, truncated };
  }

  function recording() {
    const points = checkpoints.slice();
    if (history.length % checkpointInterval) points.push(checkpoint(observe()));
    return {
      version: { ...version },
      config: { ...config },
      actions: history.slice(),
      checkpoints: structuredClone(points),
    };
  }

  reset(options);
  return { reset, observe, actions, actionMask, step, recording };
}

export function* replayFrames(log) {
  if (!log || !Object.keys(version).every((key) => log.version?.[key] === version[key]))
    throw new Error('Incompatible Journey replay version or data');
  if (
    !log.config ||
    !Array.isArray(log.actions) ||
    !Array.isArray(log.checkpoints) ||
    log.actions.some((id) => typeof id !== 'string' || id === 'expert')
  )
    throw new TypeError('Invalid Journey recording');
  const sim = createSimulation(log.config);
  let index = 0;
  function verify(frame) {
    if (frame.tick % checkpointInterval === 0 || frame.tick === log.actions.length) {
      const expected = log.checkpoints[index++];
      const actual = checkpoint(frame);
      if (
        expected?.tick !== actual.tick ||
        expected.reason !== actual.reason ||
        JSON.stringify(expected.ego) !== JSON.stringify(actual.ego) ||
        JSON.stringify(expected.actors) !== JSON.stringify(actual.actors)
      )
        throw new Error('Replay diverged at tick ' + frame.tick);
    }
    if (frame.tick === log.actions.length && index !== log.checkpoints.length)
      throw new Error('Unexpected replay checkpoints');
    return frame;
  }
  yield verify(sim.observe());
  for (const id of log.actions) yield verify(sim.step(id).observation);
}

export function replay(log, onFrame) {
  let final;
  for (const frame of replayFrames(log)) {
    final = frame;
    onFrame?.(frame);
  }
  return final;
}
