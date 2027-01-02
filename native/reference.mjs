function mix(x) {
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
  return (x ^ (x >>> 16)) >>> 0;
}
function reference(meta, data, { start, seed, route, horizon = 600, vehicle = 'car' }) {
  if (
    !Number.isInteger(start) ||
    start < 0 ||
    start >= meta.edges ||
    !Number.isInteger(seed) ||
    seed < 0 ||
    seed > 0xffffffff
  )
    throw Error('Invalid start');
  if (
    route &&
    (!Array.isArray(route) ||
      !route.every(Number.isInteger) ||
      route.length > 2048 ||
      route[0] !== start ||
      !['car', 'van'].includes(vehicle) ||
      !Number.isInteger(horizon) ||
      horizon < 1 ||
      horizon > 36000)
  )
    throw Error('Invalid itinerary');
  const path = [];
  let id = start,
    length = 0;
  while (path.length < 2048) {
    const [x, y, dx, dy, len, limit, lanes, cross, junction, first, count, from, to] =
      data.subarray(id * meta.stride, (id + 1) * meta.stride);
    path.push({
      x,
      y,
      dx,
      dy,
      len,
      limit,
      lanes,
      cross,
      junction,
      width: Math.abs(data[data.length - meta.edges + id]),
      from,
      to,
      id,
      begin: length,
      end: length + len,
    });
    length += len;
    if (route) {
      if (path.length === route.length) break;
      id = route[path.length];
      const p = meta.edges * meta.stride + first;
      if (!data.subarray(p, p + count).includes(id)) throw Error('Invalid turn');
      continue;
    }
    if (length >= 650 || !count) break;
    const offset = mix(seed + path.length) % count;
    let next;
    for (let j = 0; j < count; j++) {
      const candidate = data[meta.edges * meta.stride + first + ((offset + j) % count)];
      if (!path.some((e) => e.id === candidate)) {
        next = candidate;
        break;
      }
    }
    if (next === undefined) break;
    id = next;
  }
  const at = (s) => path.find((e) => e.end > s) ?? path.at(-1);
  function crossing(e, time) {
    const phase = ((mix(seed + e.to) + time) >>> 0) % 120;
    let start, duration, halfLength, type;
    if (e.cross && phase < 30) {
      [start, duration, halfLength, type] = [0, 29, 0.35, 1];
    } else if (e.cross && phase >= 60 && phase < 73) {
      [start, duration, halfLength, type] = [60, 12, 0.9, 2];
    } else if (e.junction && phase >= 85 && phase < 110) {
      [start, duration, halfLength, type] = [85, 24, 2.3, 3];
    } else return null;
    const span = e.width / 2 + halfLength;
    const d = -span + (2 * span * (phase - start)) / duration;
    return { type, x: e.x + e.len * e.dx - d * e.dy, y: e.y + e.len * e.dy + d * e.dx };
  }

  return { path, at, crossing, plans: [] };
}

export function verify(meta, data, log, wasm) {
  if (
    log.format !== 2 ||
    log.task !== 'Journey-v0' ||
    log.graph !== meta.hash ||
    !Array.isArray(log.actions) ||
    !log.actions.length ||
    log.actions.length > 36000 ||
    !Array.isArray(log.frames) ||
    log.frames.length !== log.actions.length ||
    !log.config ||
    (!log.config.route && (log.config.horizon || log.config.vehicle))
  )
    throw Error('Incompatible recording');
  const sim = reference(meta, data, log.config);
  if (log.config.route) {
    const { route, seed, horizon, vehicle } = log.config;
    new Int32Array(wasm.memory.buffer, wasm.ids(), route.length).set(route);
    if (!wasm.itinerary(route.length, seed, horizon, Number(vehicle === 'van')))
      throw Error('Invalid itinerary');
  } else if (wasm.fr_reset(log.config.start, log.config.seed) !== sim.path.length)
    throw Error('Route mismatch');
  log.actions.forEach((a, i) => {
    if (!Array.isArray(a) || a.length !== 10 || !a.every(Number.isFinite))
      throw Error('Wrong action space');
    const ptr = wasm.fr_step(...a);
    if (!ptr) throw Error('Unexpected terminal step');
    const expected = new Float64Array(wasm.memory.buffer, ptr, 56);
    const points = new Float64Array(wasm.memory.buffer, wasm.samples(), 102).slice();
    sim.plans.push({
      age: expected[52],
      long: (t) => ({ p: points[2 * Math.round(10 * t)] }),
      lat: (t) => ({ p: points[2 * Math.round(10 * t) + 1] }),
    });
    const values = log.frames[i];
    if (
      !Array.isArray(values) ||
      values.length !== expected.length ||
      expected.some(
        (v, j) =>
          !Number.isFinite(v) || !Number.isFinite(values[j]) || Math.abs(values[j] - v) > 1e-6,
      )
    )
      throw Error('Replay mismatch at tick ' + (i + 1));
  });
  if (!log.frames.at(-1)[8]) throw Error('Incomplete recording');
  return sim;
}
