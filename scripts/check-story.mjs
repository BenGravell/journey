import { readFileSync } from 'node:fs';
import { strict as assert } from 'node:assert';
import { dictionary, duration, sampleRate } from 'journey/motion';
import { createSimulation, replay } from 'journey';

assert.deepEqual(dictionary, JSON.parse(readFileSync(process.argv[2], 'utf8')));
assert.equal(duration, 5);
assert.equal(sampleRate, 10);
for (const path of ['journey/viewer', 'journey/viewer.css'])
  assert.ok(readFileSync(new URL(import.meta.resolve(path))).length);
const sim = createSimulation({ seed: 23, maxSteps: 1 });
const { observation } = sim.step('expert');
assert.deepEqual(replay(sim.recording()), observation);
