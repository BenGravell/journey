import { test, expect } from '@playwright/test';
import { createSimulation } from 'journey';

test('load a failed policy episode and return to the live expert', async ({ page }) => {
  const sim = createSimulation({ seed: 23, maxSteps: 50 });
  for (let i = 0; i < 50; i++) {
    if (sim.step('a:0:3').terminated) break;
  }
  const recording = sim.recording();
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('./');
  const input = page.locator('input[type=file]');
  const open = (log) =>
    input.setInputFiles({
      name: 'episode.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify(log)),
    });
  await open({});
  await expect(page.getByRole('alert')).toBeVisible();
  await open(recording);
  const status = page.getByLabel('Replay status');
  await expect(status).toContainText('collision');
  await expect(page.getByLabel('Jump to leg')).toBeDisabled();
  await expect(page.getByRole('button', { name: 'Emergency mode' })).toBeDisabled();
  await page.getByRole('button', { name: 'Live drive' }).click();
  await expect(status).toHaveCount(0);
  await expect(page.getByLabel('Jump to leg')).toBeEnabled();
  await expect(page.locator('canvas[data-renderer="pixi"]')).toBeVisible();
  expect(errors).toEqual([]);
});
