// From Journey root: node native/bench-motion.mjs [path-to-zig]
// Measures two independent kernels on prepacked data, not a complete planner tick.
import { readFileSync, mkdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { startMission, stepMission } from '../src/features/planner/mission.js';
import { axis, duration } from '../src/features/planner/quinticAxis.js';
import { sampleRate } from '../src/features/planner/quinticPlanner.js';
import { projectStart, referenceLine } from '../src/features/planner/frenetReference.js';
import { projectRoute } from '../src/features/planner/worldPose.js';
import { carCenterOffset } from '../src/visualization/carGeometry.js';

if (duration !== 5 || sampleRate !== 10) throw Error('Update the C sampling grid');
const zig = process.argv[2] ?? 'zig';
mkdirSync('build/native', { recursive: true });
const base = 'build/native/motion_bench';
execFileSync(zig, [
  'cc',
  '-target',
  'wasm32-freestanding',
  '-O3',
  '-ffp-contract=off',
  '-nostdlib',
  '-c',
  'native/motion_bench.c',
  '-o',
  base + '.o',
]);
execFileSync(zig, [
  'wasm-ld',
  '--no-entry',
  '--export=__heap_base',
  base + '.o',
  '-o',
  base + '.wasm',
]);
const {
  instance: { exports: w },
} = await WebAssembly.instantiate(readFileSync(base + '.wasm'));

function bench(name, input, size, runJS, runC, table = new Float64Array()) {
  if (!size) throw Error('Empty fixture');
  const js = new Float64Array(size),
    copy = new Float64Array(size);
  const a = w.__heap_base.value,
    b = a + input.byteLength,
    c = b + js.byteLength;
  const bytes = c + table.byteLength - w.memory.buffer.byteLength;
  if (bytes > 0) w.memory.grow(Math.ceil(bytes / 65536));
  const src = new Float64Array(w.memory.buffer, a, input.length);
  const dst = new Float64Array(w.memory.buffer, b, size);
  new Float64Array(w.memory.buffer, c, table.length).set(table);
  const tests = {
    js: () => runJS(js),
    wasm: () => runC(a, b, c),
    wasmWithCopies: () => {
      src.set(input);
      runC(a, b, c);
      copy.set(dst);
    },
  };
  tests.js();
  tests.wasmWithCopies();
  const maxError = js.reduce((max, v, i) => Math.max(max, Math.abs(v - copy[i])), 0);
  if (!(maxError <= 1e-8)) throw Error(name + ' error ' + maxError);
  const timings = {};
  for (let i = 0; i < 60; i++)
    for (const [key, run] of Object.entries(tests)) {
      const t = performance.now();
      run();
      const elapsed = performance.now() - t;
      if (i >= 15) (timings[key] ??= []).push(elapsed);
    }
  const medianMs = Object.fromEntries(
    Object.entries(timings).map(([k, v]) => [k, +v.sort((a, b) => a - b)[22].toFixed(3)]),
  );
  console.log(name, { maxError, medianMs });
}

for (const leg of [0, 2, 11]) {
  const initial = startMission(leg),
    { road, ego } = initial;
  const { paths } = stepMission(initial, { fullPlan: true }).plan;
  const line = referenceLine(road),
    { q, d, h, frame } = projectStart(line, ego);
  const yaw = ego.heading - Math.atan2(frame.sin, frame.cos);
  const proposals = paths.filter((p) => p.constantAcceleration === null);
  // Start-of-leg fixtures have no inherited acceleration. Supply exp(skew)
  // to the freestanding kernel so it needs no imported math library.
  const params = Float64Array.from(
    proposals.flatMap(({ terminal: t, skew }) => {
      const end = line(t.q);
      return [
        q,
        (ego.speed * Math.cos(yaw)) / h,
        0,
        t.q,
        t.speed / (end.length - t.lateral * end.turn),
        d,
        ego.speed * Math.sin(yaw),
        0,
        t.lateral,
        Math.exp(skew),
      ];
    }),
  );
  const n = proposals.length;
  bench(
    'leg ' + leg + ' curves ' + n,
    params,
    n * 50 * 6,
    (out) => {
      let j = 0;
      for (let i = 0; i < n; i++) {
        const k = i * 10,
          u = params;
        const S = axis(u[k], u[k + 1], u[k + 2], u[k + 3], u[k + 4]);
        const D = axis(u[k + 5], u[k + 6], u[k + 7], u[k + 8], 0, proposals[i].skew);
        for (let m = 1; m <= 50; m++) {
          const s = S(m / 10),
            l = D(m / 10);
          out[j++] = s.p;
          out[j++] = s.v;
          out[j++] = s.a;
          out[j++] = l.p;
          out[j++] = l.v;
          out[j++] = l.a;
        }
      }
    },
    (a, b) => w.curves(a, b, n),
  );
  const { samples } = road;
  const table = new Float64Array((samples.length - 1) * 10);
  for (let i = 0; i < samples.length - 1; i++) {
    const a = samples[i],
      b = samples[i + 1];
    table.set(
      [
        a.x,
        a.y,
        b.x - a.x,
        b.y - a.y,
        Math.cos(a.tangent),
        Math.sin(a.tangent),
        Math.cos(b.tangent) - Math.cos(a.tangent),
        Math.sin(b.tangent) - Math.sin(a.tangent),
        a.offset,
        b.offset - a.offset,
      ],
      i * 10,
    );
  }
  const points = Float64Array.from(
    paths.flatMap((path) =>
      path.worldPoints.flatMap(([x, y], i) => {
        const heading = ego.heading + path.rollout.headings[i];
        return [
          x + carCenterOffset * Math.cos(heading),
          y + carCenterOffset * Math.sin(heading),
          path.points[i][0] + carCenterOffset,
        ];
      }),
    ),
  );
  const count = points.length / 3,
    temp = [0, 0];
  bench(
    'leg ' + leg + ' projections ' + count,
    points,
    count * 2,
    (out) => {
      for (let i = 0; i < count; i++) {
        projectRoute(road, points[i * 3], points[i * 3 + 1], points[i * 3 + 2], temp);
        out[2 * i] = temp[0];
        out[2 * i + 1] = temp[1];
      }
    },
    (a, b, c) => w.project(c, a, b, count, samples.length - 2),
    table,
  );
}
