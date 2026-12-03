import { readFileSync } from 'node:fs'
import { expect, type Page, test } from '@playwright/test'
import type { Manifest } from '../src/data/types.gen'

// One walk through the built site as a visitor takes it. Screenshots of each stop are written to
// test-results/ as the record of the run.
const manifest = JSON.parse(readFileSync(new URL('../public/data/manifest.json', import.meta.url), 'utf8')) as Manifest
const latest = manifest.patches.find((p) => p.id === manifest.defaultPatch)!

function watchErrors(page: Page): string[] {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()))
  page.on('response', (r) => r.status() >= 400 && errors.push(`${r.status()} ${r.url()}`))
  return errors
}

test('patch day replay, model arena and findings', async ({ page }, info) => {
  const errors = watchErrors(page)
  const shot = (name: string) => page.screenshot({ path: info.outputPath(`${name}.png`), fullPage: true })

  // The site opens on the latest scored patch and plays the reveal once.
  await page.goto('/')
  await expect(page).toHaveURL(new RegExp(`/patch/${latest.id}$`))
  const scorecard = page.getByTestId('tally')
  await expect(scorecard).toBeVisible()
  await expect(scorecard).toContainText('changed champions moved as called')

  // Portraits in view have loaded.
  const portraits = await page.locator('img[src*="/champions/"]').evaluateAll((imgs) =>
    imgs.filter((i): i is HTMLImageElement => i instanceof HTMLImageElement && i.complete).map((i) => i.naturalWidth),
  )
  expect(portraits.length).toBeGreaterThan(10)
  expect(portraits.every((w) => w > 0)).toBe(true)
  await shot('1-reality')

  // Back to patch day: actuals, verdicts and scores are hidden; then reveal them again.
  await page.getByRole('button', { name: 'Forecast', exact: true }).click()
  await expect(page).toHaveURL(/state=forecast/)
  await expect(scorecard).toBeHidden()
  await shot('2-forecast')
  await page.getByTestId('reveal').click()
  await expect(scorecard).toBeVisible()

  // The prose model makes LightGBM's calls; the Reddit crowd does not.
  await page.getByTestId('model-select').selectOption('text_B_modernbert_ft')
  const changed = async () => Number((await page.getByTestId('switch-note').innerText()).match(/(\d+) of \d+/)?.[1])
  await expect(page.getByTestId('switch-note')).toContainText('ModernBERT')
  expect(await changed()).toBeLessThanOrEqual(1)
  await page.getByTestId('model-select').selectOption('crowd')
  await expect(page.getByTestId('switch-note')).toContainText('Reddit crowd')
  expect(await changed()).toBeGreaterThan(5)
  await page.waitForTimeout(800) // let the rows finish moving before the picture
  await shot('3-crowd')
  await page.getByTestId('model-select').selectOption('lightgbm_oof')

  // Whole pool: the misses are listed, and a row opens the inspector with its note lines.
  await page.getByRole('tab', { name: /Whole pool/ }).click()
  await expect(page.getByTestId('missed')).toBeVisible()
  await page.locator('[data-testid^="call-"]').first().click()
  const inspector = page.getByTestId('inspector')
  await expect(inspector).toBeVisible()
  await expect(inspector.getByText('Patch notes')).toBeVisible()
  await shot('4-pool-inspector')
  await page.keyboard.press('Escape')
  await expect(inspector).toBeHidden()

  // A Riot patch that pro play skipped resolves to the pro patch that covers it.
  await page.getByRole('searchbox').or(page.getByLabel(/Look up a patch/)).fill('26.19')
  await page.keyboard.press('Enter')
  await expect(page.getByRole('status')).toContainText('26.19')
  await expect(page.getByTestId('patch-id')).toHaveValue('26.20')

  // A patch without actuals is a forecast, and says so.
  await page.goto('/patch/26.22')
  await expect(page.getByTestId('forecast-note')).toBeVisible()
  await shot('5-forecast-only')

  await page.goto('/findings')
  await expect(page.getByTestId('arena').getByRole('row').nth(1)).toContainText('LightGBM')
  await expect(page.getByTestId('arena')).toContainText('0.261')
  await expect(page.getByTestId('finding-H1')).toContainText('Not supported')
  await shot('6-findings')

  await page.goto('/method')
  await expect(page.getByRole('heading', { name: 'Method' })).toBeVisible()

  expect(errors).toEqual([])
})

test('reduced motion lands on the scored state at once', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto(`/patch/${latest.id}`)
  await expect(page.getByTestId('tally')).toBeVisible({ timeout: 1500 })
  await expect(page.getByTestId(`call-${'Cassiopeia'}`).locator('[data-rv="verdict"]')).toBeVisible()
})
