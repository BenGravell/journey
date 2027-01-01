import { test, expect } from '@playwright/test';

test('standalone Stockholm drive works under a Pages subpath', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('response', (res) => {
    if (res.status() >= 400) errors.push(res.url());
  });
  const button = (name) => page.getByRole('button', { name, exact: true });
  await page.goto('./');
  const map = page.locator('canvas[data-renderer="pixi"]');
  await expect(map).toBeVisible();
  const progress = page.locator('.highway-distance strong').first();
  await expect(progress).not.toHaveText('0 m');
  await button('Pause').click();
  const paused = await progress.innerText();
  await button('Guide').click();
  await expect(page.getByRole('dialog')).toBeVisible();
  await button('Back to drive').click();
  await expect(progress).toHaveText(paused);
  await button('Play').click();
  await expect(progress).not.toHaveText(paused);
  const oldMap = await map.elementHandle();
  await button('Restart').click();
  await oldMap.waitForElementState('hidden');
  await expect(map).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  await expect.poll(async () => (await map.boundingBox())?.height).toBeGreaterThan(240);
  await expect(button('Guide')).toBeInViewport();
  await expect(page.getByRole('alert')).toHaveCount(0);
  expect(errors).toEqual([]);
});
