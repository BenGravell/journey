import { createSimulation, stockholmRoute as road } from '../src/simulation.js';
import { referenceLine } from '../src/features/planner/frenetReference.js';
import { writeFileSync } from 'node:fs';
import { carLength, carWidth, carCenterOffset } from '../src/visualization/carGeometry.js';

// Export map geometry and the scripted lead car only. The native ego is integrated online.
const sim = createSimulation({ seed: 23, maxSteps: 50 });
const initial = sim.observe().ego;
const line = referenceLine(road);
const knots = road.samples.slice(0, 130).map(({ x, y, tangent, limit }, i) => {
  const f = line(i);
  if (limit !== 20) throw Error('Review speed limit');
  return [f.x, f.y, f.cos * f.length, f.sin * f.length, x, y, Math.cos(tangent), Math.sin(tangent)];
});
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
