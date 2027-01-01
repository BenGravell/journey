import { startMission, createSimulation, stockholmRoute as road } from '../src/simulation.js';
import { referenceLine } from '../src/features/planner/frenetReference.js';
import { writeFileSync } from 'node:fs';
import { carLength, carWidth, carCenterOffset } from '../src/visualization/carGeometry.js';

// Export geometry, Phase 7 lead poses and Phase 8 starting states.
const sim = createSimulation({ seed: 23, maxSteps: 50 });
const initial = sim.observe().ego;
const line = referenceLine(road);
const knots = road.samples.slice(0, 400).map(({ x, y, tangent, limit }, i) => {
  const f = line(i);
  if (limit !== 20) throw Error('Review speed limit');
  return [f.x, f.y, f.cos * f.length, f.sin * f.length, x, y, Math.cos(tangent), Math.sin(tangent)];
});
// The fastest allowed ego covers 156 m in 6 s. Reserve another 212.5 m
// for the 5 s action lookahead. NPCs start at or before 190 m.
if (knots.length < 380 || road.exit < 400) throw Error('Insufficient freeway geometry');
const seeds = [1, 12, 20, 30, 32, 33, 50, 51, 72, 77, 80, 123];
const traffic = seeds.map((seed) => {
  const { traffic } = startMission(0, 'stockholm', undefined, seed);
  if (
    traffic.length !== 8 ||
    traffic.some(
      (car, i) =>
        car.id !== i ||
        !car.through ||
        car.nextChange <= 6 ||
        car.x + 6 * car.speed >= 280 ||
        car.speed !== 20 * car.pace,
    )
  )
    throw Error('Unsupported seed ' + seed);
  return traffic.flatMap((car) => [car.x, car.speed, car.lane]);
});
const through = road.throughRoad.samples.slice(0, 400).map(({ x, y, tangent }) => [x, y, tangent]);
if (through.length !== 400) throw Error('Missing through road');
const lead = [];
for (let i = 0; i <= 50; i++) {
  const { x, y, heading, speed } = sim.observe().actors.find((a) => a.id === 0);
  lead.push([x, y, heading, speed]);
  if (i < 50) sim.step('a:0:0');
}
function table(name, rows) {
  return (
    'static const double ' +
    name +
    '[][' +
    rows[0].length +
    ']={\n' +
    rows.map((row) => '{' + row.join(',') + '}').join(',\n') +
    '\n};\n'
  );
}
writeFileSync(
  process.argv[2],
  table('knots', knots) +
    table('initial_traffic', traffic) +
    table('mainline', through) +
    'static const int traffic_seeds[]={' +
    seeds.join(',') +
    '};\n' +
    table('lead_car', lead) +
    'static const double start_pose[]={' +
    [initial.x, initial.y, initial.heading, initial.speed].join(',') +
    '};\n' +
    'static const double vehicle_length=' +
    carLength +
    ', vehicle_width=' +
    carWidth +
    ', center_offset=' +
    carCenterOffset +
    ';\n',
);
