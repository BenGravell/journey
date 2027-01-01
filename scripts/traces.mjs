import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { createSimulation, replay } from '../src/episode.js';
import { routeTrip, snapRoad } from '../src/features/planner/city.js';
import {
  customRoute,
  packSamples,
  redirectMission,
  startMission,
  stepMission,
  worldPose,
} from '../src/features/planner/mission.js';
import { setEmergencyMode } from '../src/features/planner/roadPlanner.js';

const traces = {};
function frame(ego, action, reason, contacts = []) {
  return [action, reason, contacts.map((c) => c.type ?? c), ego.x, ego.y, ego.heading, ego.speed];
}

function episode(collision) {
  if (collision) {
    const log = JSON.parse(readFileSync(new URL('../tests/story-collision.json', import.meta.url)));
    const rows = [];
    replay(log, (o) =>
      rows.push(frame(o.ego, log.actions[o.tick - 1] ?? null, o.reason, o.collisions)),
    );
    return rows;
  }
  const sim = createSimulation();
  const rows = [frame(sim.observe().ego, null, null)];
  while (!rows.at(-1)[1]) {
    const { action, observation: o } = sim.step('expert');
    rows.push(frame(o.ego, action, o.reason, o.collisions));
  }
  assert.equal(rows.at(-1)[1], 'arrival');
  return rows;
}

function reroute() {
  let s = startMission(3);
  const rows = [frame(s.ego, null, null)];
  for (let i = 0; i < 100; i++) {
    let event = null;
    if (i === 8) {
      const start = Math.floor(s.ego.station);
      const join = start + Math.ceil(14 + s.ego.speed * 2);
      const at = worldPose(s.road, join, 0, 0, true);
      const trip = routeTrip(snapRoad(at, 12), snapRoad({ x: 2000, y: -2750 }, 300), at.heading);
      const { samples, legs } = customRoute(trip);
      s = redirectMission(s, {
        start,
        join,
        values: packSamples(samples),
        legs,
        size: trip.size,
        viewBox: trip.viewBox,
      });
      event = 'reroute';
    }
    if (i === 12 || i === 72) {
      setEmergencyMode(s.ego, s.road, i === 12);
      event = s.ego.emergencyMode ? 'siren-on' : 'siren-off';
    }
    s = stepMission(s);
    assert.ok(!s.collision && !s.complete);
    rows.push(frame(s.ego, s.plan.best.id, event, s.collisions));
  }
  return rows;
}

const file = new URL('../tests/stockholm-traces.json', import.meta.url);
const record = process.argv.includes('--record');
const expected = record ? null : JSON.parse(readFileSync(file, 'utf8'));
for (const [name, run] of Object.entries({
  collision: () => episode(true),
  emergencyReroute: reroute,
  defaultDrive: () => episode(false),
})) {
  const rows = run();
  console.log(name, rows.length - 1, 'ticks', rows.at(-1));
  if (record) traces[name] = rows;
  else {
    assert.equal(rows.length, expected[name].length, name);
    rows.forEach((row, tick) => {
      const reference = expected[name][tick];
      const label = name + ' tick ' + tick;
      assert.deepEqual(row.slice(0, 3), reference.slice(0, 3), label);
      for (const i of [3, 4, 5, 6])
        assert.ok(
          Math.abs(row[i] - reference[i]) <= (i === 5 ? 1e-6 : 1e-4),
          label + ' field ' + i,
        );
    });
  }
}
if (record)
  writeFileSync(
    file,
    '{\n' +
      Object.entries(traces)
        .map(
          ([name, rows]) =>
            JSON.stringify(name) +
            ':[\n' +
            rows.map((row) => JSON.stringify(row)).join(',\n') +
            '\n]',
        )
        .join(',\n') +
      '\n}\n',
  );
