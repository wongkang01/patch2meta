import { defineConfig } from '@playwright/test'

// Tests the production build. Set E2E_BASE_URL to test a server that is already running
// (for example https://patch2meta.web.localhost behind Portless); otherwise `vite preview` is started here.
const external = process.env.E2E_BASE_URL

export default defineConfig({
  testDir: 'e2e',
  outputDir: 'test-results',
  reporter: [['list']],
  use: {
    baseURL: external ?? 'http://127.0.0.1:4173',
    ignoreHTTPSErrors: true,
    viewport: { width: 1440, height: 1000 },
  },
  webServer: external
    ? undefined
    : { command: 'pnpm exec vite preview --port 4173 --strictPort --host 127.0.0.1', url: 'http://127.0.0.1:4173', reuseExistingServer: true },
})
