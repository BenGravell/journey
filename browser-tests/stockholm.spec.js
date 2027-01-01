import { test, expect } from '@playwright/test';
import { existsSync, readFileSync } from 'node:fs';

test('Legendre planning replays and rejects a changed lateral skew', async ({ page }) => {
  const viewer = new URL('../build/native/replay.html', import.meta.url);
  test.skip(!existsSync(viewer), 'Run python -m native.build --wasm');
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(viewer.href);
  await expect(page.locator('#status')).toContainText(
    'Verified · Seed 1006 · 49 ticks · Collision',
  );
  await page.getByText('Full atlas').click();
  await page.getByRole('slider').press('End');
  await expect(page.locator('#stats')).toContainText('4.9 s');
  const log = JSON.parse(readFileSync(new URL('../tests/legendre-policy.json', import.meta.url)));
  log.actions[0][9] += 0.2;
  await page
    .locator('input[type=file]')
    .setInputFiles({
      name: 'drive.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify(log)),
    });
  await expect(page.locator('#status')).toContainText('Replay mismatch');
  expect(errors).toEqual([]);
});
