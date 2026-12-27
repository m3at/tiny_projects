import { firefox } from 'playwright'
import assert from 'node:assert/strict'
import { prefectures } from '../src/data.ts'
import { createServer } from 'vite'

const browser = await firefox.launch()
let server
try {
  let url = process.env.TEST_URL
  if (!url) {
    server = await createServer({
      cacheDir: 'node_modules/.vite-test',
      server: { host: '127.0.0.1', port: 0 },
    })
    await server.listen()
    url = server.resolvedUrls.local[0]
  }
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' })
  const errors = []
  page.on('pageerror', (e) => {
    console.log(e)
    errors.push(e)
  })
  page.setDefaultTimeout(5000)
  const action = (a) => page.click('[data-action="' + a + '"]')
  const text = (s) => page.locator(s).innerText()
  await page.goto(url)
  await action('explore')
  await page.waitForSelector('canvas[tabindex]')
  await page.waitForSelector('.card h1')
  const map = page.locator('canvas[tabindex]')
  assert.equal(await page.locator('canvas.boats').count(), 1)
  const points = []
  for (const p of prefectures) {
    await page.focus('canvas[tabindex]')
    await page.keyboard.press('ArrowRight')
    await page.keyboard.press('Enter')
    assert.equal(await text('.card h1'), p.name.en)
    const pt = await page.evaluate(async () => {
      await new Promise(requestAnimationFrame)
      const el = document.querySelector('.pin')
      return [el.offsetLeft, el.offsetTop + el.parentElement.offsetTop]
    })
    points.push(pt)
  }
  await page.mouse.move(...points[46])
  await page.waitForSelector('.pin', { state: 'hidden' })
  await map.blur()
  for (const p of prefectures) {
    await page.mouse.click(...points[p.id - 1])
    assert.equal(await text('.card h1'), p.name.en)
  }
  console.log('47 keyboard and 47 pointer selections passed')
  await action('quiz')
  await action('settings')
  const length = page.locator('#length')
  assert.equal(await length.inputValue(), '10')
  await page.selectOption('#region', '3')
  assert.deepEqual(await length.locator('option').allTextContents(), ['5', 'All (7)'])
  await page.selectOption('#region', '1')
  assert.equal(await length.isDisabled(), true)
  assert.equal(await length.locator('option').innerText(), 'All (1)')
  await page.selectOption('#region', '0')
  assert.equal(await length.inputValue(), '10')
  await length.selectOption('5')
  await action('apply')
  assert.equal(await text('.counter'), '1 / 5')
  await action('settings')
  await page.selectOption('#region', '1')
  await action('apply')
  assert.equal(await text('.counter'), '1 / 1')
  await page.mouse.click(...points[1])
  assert.match(await text('.card'), /Try again/)
  await action('in')
  await action('skip')
  await page.waitForSelector('.pin')
  const marker = await page.locator('.pin').boundingBox()
  assert.ok(Math.abs(marker.x + marker.width / 2 - points[0][0]) < 2)
  await action('next')
  await action('review')
  await page.mouse.click(...points[0])
  await page.waitForSelector('[data-action="new"]')
  assert.match(await text('.card'), /1 \/ 1/)
  await action('new')
  for (const mode of [1, 2, 3, 4]) {
    await action('modes')
    await action('mode' + mode)
    if (mode === 3 || mode === 2)
      assert.ok(
        await page.locator('.clue img').evaluate(async (el) => {
          await el.decode()
          return el.naturalWidth > 0
        }),
      )
    await action('hint')
    await action('hint')
    await action('next')
    await action('new')
  }
  await action('language')
  await action('ja')
  await page.waitForSelector('rt')
  await action('language')
  await page.uncheck('#ruby')
  await action('ja')
  assert.equal(await page.locator('rt').count(), 0)
  await page.setViewportSize({ width: 390, height: 844 })
  await action('explore')
  await page.waitForFunction(() => document.querySelector('canvas[tabindex]').clientWidth === 390)
  await page.mouse.click(302, 184)
  assert.equal(await text('.card h1'), '北海道')
  const inset = await page.locator('.inset').boundingBox()
  await page.mouse.click(inset.x + inset.width / 2, inset.y + inset.height / 2)
  assert.equal(await text('.card h1'), '沖縄県')
  await page.setViewportSize({ width: 320, height: 568 })
  await action('quiz')
  await action('skip')
  await action('next')
  const review = await page.locator('[data-action="review"]').boundingBox()
  const title = await page.locator('h1').boundingBox()
  assert.ok(review.y > title.y + title.height)
  await page.route('**/geo.png', (r) => r.abort())
  await page.reload()
  await page.waitForSelector('[data-action="retry"]')
  await page.unroute('**/geo.png')
  await action('retry')
  await page.waitForSelector('.clue')
  assert.deepEqual(errors, [])
  console.log('Round, review, modes, language, mobile and recovery passed')
} finally {
  await browser.close()
  await server?.close()
}
