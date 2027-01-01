import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './browser-tests',
  timeout: 90000,
  expect: { timeout: 30000 },
  use: {
    baseURL: 'http://127.0.0.1:4189/journey/',
    channel: process.env.PLAYWRIGHT_CHANNEL,
    launchOptions: { args: ['--enable-unsafe-swiftshader'] },
  },
  webServer: {
    command: `"${process.execPath}" node_modules/vite/bin/vite.js preview --base /journey/ --host 127.0.0.1 --port 4189 --strictPort`,
    url: 'http://127.0.0.1:4189/journey/',
  },
});
