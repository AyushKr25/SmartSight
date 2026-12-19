import { defineConfig } from '@playwright/test'
export default defineConfig({
  testMatch: 'smartsight.spec.js',
  timeout: 90000,
  workers: 1,
  use: {
    baseURL: process.env.SITE || 'http://127.0.0.1:4173',
    channel: process.env.BROWSER_CHANNEL || 'chrome',
    launchOptions: { args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'] },
  },
  webServer: process.env.SITE
    ? undefined
    : {
        command: 'npm run preview -- --host 127.0.0.1 --port 4173 --strictPort',
        url: 'http://127.0.0.1:4173',
      },
})
