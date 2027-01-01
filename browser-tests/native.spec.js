import { test, expect } from '@playwright/test';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createSimulation, replay } from 'journey';

const file = new URL('../tests/native-policy.json', import.meta.url);
const log = JSON.parse(readFileSync(file, 'utf8'));
const wasm = new URL('../build/native/journey.wasm', import.meta.url);

test('the production viewer replays a native PPO drive', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (err) => errors.push(err.message));
  expect(replay(log).reason).toBe('time-limit');
  await page.goto('./');
  await page.locator('input[type=file]').setInputFiles(fileURLToPath(file));
  await expect(page.getByLabel('Replay status')).toContainText('time-limit');
  await expect(page.getByRole('alert')).toHaveCount(0);
  expect(errors).toEqual([]);
});

test('the C kernel compiled to WebAssembly follows the policy and collision runs', async ({
  page,
}) => {
  test.skip(!existsSync(wasm), 'Run python -m native.build --wasm first');
  const bytes = Array.from(readFileSync(wasm));
  const ids = [-3, -1, 0, 1, 2, 3].map((a) => 'a:0:' + a);
  for (const actions of [log.actions, Array(50).fill('a:0:3')]) {
    const sim = createSimulation(log.config);
    const indices = actions.map((id) => ids.indexOf(id));
    const actual = await page.evaluate(
      async ({ bytes, indices }) => {
        const { instance } = await WebAssembly.instantiate(new Uint8Array(bytes), {
          env: Object.assign(Object.create(Math), { fmax: Math.max }),
        });
        const { reset, step, memory } = instance.exports;
        reset();
        return indices.map((i) => {
          const ptr = step(i);
          if (!ptr) throw Error('Unexpected episode end');
          return [...new Float64Array(memory.buffer, ptr, 5)];
        });
      },
      { bytes, indices },
    );
    actions.forEach((action, i) => {
      const { ego, reason } = sim.step(action).observation;
      const expected = [ego.x, ego.y, ego.heading, ego.speed, Number(reason === 'collision')];
      expected.forEach((value, k) => expect(Math.abs(actual[i][k] - value)).toBeLessThan(1e-6));
    });
  }
});
