import { test, expect } from '@playwright/test'
import { readFile } from 'node:fs/promises'

test.beforeEach(async ({ page }) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'Object detection' })).toBeVisible()
})

test('local inference, details, confidence and both exports', async ({ page }) => {
  const posted = []
  page.on('request', (r) => {
    if (r.method() === 'POST') posted.push(r.url())
  })
  await page.locator('input[type=file]').setInputFiles('public/coast.webp')
  await expect(page.getByText('coast.webp')).toBeVisible()
  await expect(page.locator('section[role=status]')).toHaveCount(0, { timeout: 60000 })
  await expect(page.locator('[role=alert]')).toHaveCount(0)
  await expect(page.locator('li')).toHaveCount(4)
  expect(posted).toEqual([])
  await page.getByRole('button', { name: /Inspect Bicycle/ }).click()
  await expect(page.getByText(/px · Class 1$/)).toBeVisible()
  await page.getByRole('button', { name: 'Hide boxes' }).click()
  await expect(page.locator('figure button')).toHaveCount(0)
  await page.getByRole('button', { name: 'Show boxes' }).click()
  const slider = page.getByRole('slider')
  await slider.press('End')
  await expect(page.locator('li')).toHaveCount(0)
  await slider.press('Home')
  await expect(page.locator('li')).toHaveCount(4)
  for (const label of ['Detection data · JSON', 'Annotated PNG']) {
    await page.getByText('Export results').click()
    const saving = page.waitForEvent('download')
    await page.getByText(label).click()
    const data = await readFile(await (await saving).path())
    if (label.includes('JSON'))
      expect(JSON.parse(data).detections.map((d) => d.class_name)).toEqual([
        'bicycle',
        'sports ball',
        'dog',
        'backpack',
      ])
    else expect(data.toString('ascii', 1, 4)).toBe('PNG')
  }
})

test('small phone, invalid input, camera and guide', async ({ page }) => {
  for (const width of [320, 390, 768, 1024]) {
    await page.setViewportSize({ width, height: 800 })
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width)
  }
  await page.setViewportSize({ width: 390, height: 844 })
  await page.getByRole('button', { name: 'Guide' }).click()
  await page.getByText('Browse all 80 categories').click()
  await expect(page.getByText(/toothbrush/)).toBeVisible()
  await page.keyboard.press('Escape')
  await page.getByRole('button', { name: 'Full screen' }).click()
  await expect(page.getByRole('button', { name: 'Exit full screen' })).toBeVisible()
  await page.keyboard.press('Escape')
  await page
    .locator('input[type=file]')
    .setInputFiles({ name: 'bad.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('invalid') })
  await expect(page.getByRole('alert')).toBeVisible()
  await page.getByText('Camera', { exact: true }).click()
  await page.getByText('Take photo').click()
  await expect(page.getByText('Camera.jpg')).toBeVisible()
  await page.getByRole('button', { name: 'Return to sample' }).click()
  await expect(page.getByText('Pacific coast')).toBeVisible()
})

test('only sends a photo when server mode is selected', async ({ page }) => {
  await page.getByText('On this device', { exact: true }).click()
  await page.getByText('Use server', { exact: true }).click()
  const sent = page.waitForResponse(
    (res) => res.url().endsWith('/detect') && res.request().method() === 'POST',
    { timeout: 80000 },
  )
  await page.locator('input[type=file]').setInputFiles('public/coast.webp')
  const response = await sent
  expect(response.ok()).toBeTruthy()
  await expect(page.locator('section[role=status]')).toHaveCount(0)
  await expect(page.locator('li')).toHaveCount(4)
})
