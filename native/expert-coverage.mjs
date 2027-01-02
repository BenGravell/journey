// Run from the repository root after python -m native.build.
import { execFileSync } from 'node:child_process';
import { startMission, stepMission } from '../src/features/planner/mission.js';
import { referenceLine, projectStart } from '../src/features/planner/frenetReference.js';
import { laneWidth } from '../src/features/planner/roadGeometry.js';

// Twice-integrated Legendre basis. Expand P_i(z) in u=t/5, then integrate
// each u^j term as 25*u^(j+2)/((j+1)*(j+2)).
function basis(u, k, velocity = false) {
  const z = [-1, 2 + 2 * k, -2 * k];
  const p = [[1], z, [-0.5], [0, 0, 0, 0, 0, 0, 0]];
  for (let i = 0; i < 3; i++) {
    p[3][i] -= 1.5 * z[i];
    for (let j = 0; j < 3; j++) {
      p[2][i + j] = (p[2][i + j] ?? 0) + 1.5 * z[i] * z[j];
      for (let h = 0; h < 3; h++) p[3][i + j + h] += 2.5 * z[i] * z[j] * z[h];
    }
  }
  return p.map((poly) =>
    poly.reduce(
      (sum, c, j) =>
        sum +
        (velocity
          ? (5 * c * u ** (j + 1)) / (j + 1)
          : (25 * c * u ** (j + 2)) / ((j + 1) * (j + 2))),
      0,
    ),
  );
}

function fit(points, velocity, skew) {
  const matrix = Array.from({ length: 4 }, () => Array(5).fill(0));
  for (let i = 1; i < points.length; i++) {
    const b = basis(i / 50, skew);
    const residual = points[i] - points[0] - (velocity * i) / 10;
    for (let j = 0; j < 4; j++) {
      for (let k = 0; k < 4; k++) matrix[j][k] += b[j] * b[k];
      matrix[j][4] += b[j] * residual;
    }
  }
  for (let j = 0; j < 4; j++) {
    let pivot = j;
    for (let k = j + 1; k < 4; k++)
      if (Math.abs(matrix[k][j]) > Math.abs(matrix[pivot][j])) pivot = k;
    [matrix[j], matrix[pivot]] = [matrix[pivot], matrix[j]];
    const divisor = matrix[j][j];
    for (let k = j; k < 5; k++) matrix[j][k] /= divisor;
    for (let i = 0; i < 4; i++) {
      if (i === j) continue;
      const factor = matrix[i][j];
      for (let k = j; k < 5; k++) matrix[i][k] -= factor * matrix[j][k];
    }
  }
  return matrix.map((row) => row[4]);
}

function scenario(leg) {
  const state = startMission(leg);
  const { ego, road } = state;
  const path = stepMission(state, { fullPlan: true }).plan.best;
  const line = referenceLine(road);
  const start = projectStart(line, ego);
  const yaw = ego.heading - Math.atan2(start.frame.sin, start.frame.cos);
  const speed = (ego.speed * Math.cos(yaw)) / start.h,
    lateralV = ego.speed * Math.sin(yaw);
  // Story station follows the rightmost lane. Recenter its nominal directional
  // lanes for a fixed-width equivalent of the opening road.
  const lanes = road.samples[Math.round(ego.station)].lanes;
  const width = lanes * laneWidth,
    origin = ((lanes - 1) * laneWidth) / 2;
  const samples = path.worldPoints.map(([x, y], i) => {
    const point = projectStart(line, { x, y, station: path.points[i][0] });
    if (!point) throw Error('Cannot project leg ' + leg + ' sample ' + i);
    return [point.q - start.q, point.d + origin];
  });
  const s = samples.map((p) => p[0]),
    d = samples.map((p) => p[1]);
  const margin = width / 2 - 0.9;
  const candidates = [];
  if (Math.abs(d[0]) > margin) throw Error('Start outside nominal width on leg ' + leg);
  for (let i = -4; i <= 4; i++) {
    const station = fit(s, speed, i / 5);
    for (let j = -4; j <= 4; j++) {
      const lateral = fit(d, lateralV, j / 5);
      const endSpeed = basis(1, j / 5, true).reduce((v, b, k) => v + b * lateral[k], lateralV);
      const action = [
        station[0] / (station[0] < 0 ? 6 : 3),
        station[1] / 2,
        station[2] / 2,
        station[3] / 2,
        i / 4,
        d.at(-1) / margin,
        endSpeed,
        lateral[2],
        lateral[3],
        j / 4,
      ].map((v) => Math.max(-1, Math.min(1, v)));
      candidates.push([width, speed, d[0], lateralV, ...action]);
    }
  }
  return { leg, id: path.id, samples, candidates };
}

const cases = Array.from({ length: 12 }, (_, i) => scenario(i));
const exe = 'build/native/expert-probe' + (process.platform === 'win32' ? '.exe' : '');
execFileSync(process.env.CC ?? 'gcc', [
  '-O3',
  '-std=c11',
  '-ffp-contract=off',
  '-Ibuild/native',
  'native/expert_probe.c',
  '-lm',
  '-o',
  exe,
]);
const input = cases.flatMap((c) => c.candidates.map((row) => row.join(' '))).join('\n') + '\n';
const output = execFileSync(exe, [], { input, encoding: 'utf8', maxBuffer: 4 * 1024 * 1024 })
  .trim()
  .split('\n');
const results = cases.map(({ leg, id, samples, candidates }) => {
  let best;
  for (const candidate of candidates) {
    const [adjusted, ...points] = output.shift().split(' ').map(Number);
    const errors = samples.map(([s, d], i) => Math.hypot(s - points[2 * i], d - points[2 * i + 1]));
    const max = Math.max(...errors);
    if (!best || max < best.max)
      best = { leg, id, max, first: errors[1], adjusted: !!adjusted, action: candidate.slice(4) };
  }
  return best;
});
if (output.length) throw Error('Unexpected probe output');
console.log(
  JSON.stringify(
    { tolerance: 0.25, covered: results.filter((r) => r.max <= 0.25).length, results },
    null,
    2,
  ),
);
