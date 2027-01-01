import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { createSimulation, replay, startMission, stepMission, stockholmRoute } from 'journey';
import version from './replayVersion.json' with { type: 'json' };

test('recording identifiers match the bundled Stockholm data and dictionary', () => {
  function digest(...files) {
    const data = files.map((file) =>
      JSON.parse(readFileSync(new URL('./features/planner/' + file + '.json', import.meta.url))),
    );
    return createHash('sha256').update(JSON.stringify(data)).digest('hex');
  }
  assert.equal(
    version.stockholm,
    digest('stockholm', 'atlas/city/roads', 'atlas/city/corners', 'atlas/city/nvdb'),
  );
  assert.equal(version.dictionary, digest('terminalStates'));
});

test('reset exposes tick zero and observations and menus do not alias simulation state', () => {
  const sim = createSimulation({ seed: 0, leg: 2 });
  const first = sim.observe();
  assert.equal(first.tick, 0);
  assert.equal(first.time, 0);
  assert.equal(first.ego.x, first.route[0].x);
  assert.equal(first.ego.y, first.route[0].y);
  const copy = sim.observe();
  copy.actors[0].x = Infinity;
  copy.ego.speed = -1;
  copy.route.length = 0;
  const actions = sim.actions();
  actions.splice(0);
  assert.ok(sim.actions().length);
  for (const invalid of ['bogus', 0, null, undefined]) {
    assert.throws(() => sim.step(invalid), RangeError);
    assert.deepEqual(sim.observe(), first);
  }
  sim.step('expert');
  assert.deepEqual(sim.reset(), first);
  assert.notDeepEqual(sim.reset({ seed: 1, leg: 2 }).actors, first.actors);
  for (const options of [
    { seed: -1 },
    { seed: 2 ** 32 },
    { leg: 12 },
    { leg: 0.1 },
    { maxSteps: 0 },
    { emergencyMode: 1 },
    { mission: 'bogus' },
  ])
    assert.throws(() => sim.reset(options));
});

test('every Stockholm leg exposes its expert choice and a score-free step reproduces it', () => {
  for (const [leg] of stockholmRoute.legs.entries()) {
    const config = { leg, seed: 23 };
    const sim = createSimulation(config);
    const menu = sim.actions();
    const ids = new Set(menu.map((a) => a.id));
    assert.equal(ids.size, menu.length);
    const vocabulary = ['brake', 'a:0:0', 'a:-4:0', 'q:0:0:p4:0.14', 'missing'];
    assert.deepEqual(
      sim.actionMask(vocabulary),
      vocabulary.map((id) => ids.has(id)),
    );
    assert.ok(ids.has('brake'));
    const expert = sim.step('expert');
    assert.ok(ids.has(expert.action));
    const legacy = stepMission(startMission(leg, 'stockholm', undefined, 23));
    assert.equal(expert.observation.ego.station, legacy.ego.station);
    assert.equal(expert.action, legacy.plan.best.id);
    sim.reset();
    assert.deepEqual(sim.step(expert.action), expert);
  }
});

test('interleaved seeds and emergency mode remain independent, including stable actor IDs', () => {
  const a = createSimulation({ leg: 2, seed: 13, emergencyMode: true, maxSteps: 10 });
  const b = createSimulation({ leg: 3, seed: 42, maxSteps: 10 });
  const reference = a.observe();
  assert.ok(reference.ego.emergencyMode);
  const frames = [reference];
  for (let i = 0; i < 10; i++) {
    const result = a.step(i % 2 ? 'brake' : 'expert');
    frames.push(result.observation);
    b.step('expert');
    const ids = result.observation.actors.map((x) => x.id);
    assert.equal(ids.length, new Set(ids).size);
    assert.equal(result.terminated, false);
    assert.equal(result.truncated, i === 9);
  }
  assert.equal(a.observe().reason, 'time-limit');
  assert.deepEqual(a.actions(), []);
  assert.throws(() => a.step('expert'), /reset/);
  const log = JSON.parse(JSON.stringify(a.recording()));
  assert.ok(!log.actions.includes('expert'));
  const replayed = [];
  assert.deepEqual(
    replay(log, (frame) => replayed.push(frame)),
    a.observe(),
  );
  assert.deepEqual(replayed, frames);
  assert.deepEqual(replay(b.recording()), b.observe());
  log.actions[0] = 'expert';
  assert.throws(() => replay(log), /Invalid/);
  log.version.engine++;
  assert.throws(() => replay(log), /Incompatible/);
  assert.deepEqual(replay(a.recording()), a.observe());
});

test('unscored acceleration can cause a collision, terminating the episode', () => {
  const sim = createSimulation({ seed: 23, maxSteps: 50 });
  let result;
  for (let i = 0; i < 50; i++) {
    result = sim.step('a:0:3');
    if (result.terminated) break;
  }
  assert.equal(result.terminated, true);
  assert.equal(result.truncated, false);
  assert.equal(result.observation.reason, 'collision');
  assert.ok(result.observation.collisions.includes('traffic'));
  assert.deepEqual(replay(sim.recording()), result.observation);
});

test('recordings check intermediate and final states, including tick zero', () => {
  const sim = createSimulation({ leg: 2 });
  assert.deepEqual(replay(sim.recording()), sim.observe());
  for (let i = 0; i < 101; i++) sim.step('brake');
  const log = sim.recording();
  assert.deepEqual(
    log.checkpoints.map((c) => c.tick),
    [0, 100, 101],
  );
  assert.deepEqual(replay(log), sim.observe());
  log.checkpoints[1].ego[0]++;
  assert.throws(() => replay(log), /tick 100/);
});

test('resetting another world keeps the same exit track for oncoming traffic', () => {
  const { road } = startMission(2, 'stockholm', undefined, 930283321);
  const station =
    road.samples.findIndex((s, i) => i > 2050 && !s.twoWay && road.samples[i - 1].twoWay) - 0.5;
  assert.ok(station > 0);
  const exit = road.oncomingExit(station);
  startMission(0, 'stockholm', undefined, 23);
  assert.equal(road.oncomingExit(station), exit);
});

test('sparse masks match the full menu through braking and at rest', () => {
  const sim = createSimulation({ leg: 2, seed: 23, emergencyMode: true });
  for (let tick = 0; tick < 24; tick++) {
    const ids = sim.actions().map((action) => action.id);
    const requested = ['missing', 'brake', ...ids, 'a:0:0', 'q:0:0:p4:0.14', null];
    const valid = new Set(ids);
    assert.deepEqual(
      sim.actionMask(requested),
      requested.map((id) => valid.has(id)),
    );
    if (sim.observe().ego.speed === 0) return;
    sim.step('brake');
  }
  assert.fail('expected a stop');
});
