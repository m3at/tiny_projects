import { firefox } from 'playwright'

const browser = await firefox.launch()
try {
  for (const deviceScaleFactor of [1, 2]) {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor })
    await page.addInitScript(() => {
      const gl = WebGL2RenderingContext.prototype
      const clear = gl.clear
      window.passes = { terrain: 0, boats: 0 }
      gl.clear = function (...args) {
        if (this.canvas.isConnected)
          window.passes[this.canvas.classList.contains('boats') ? 'boats' : 'terrain']++
        return clear.apply(this, args)
      }
    })
    await page.goto(process.env.TEST_URL || 'http://127.0.0.1:5173')
    await page.waitForSelector('.clue')
    const metrics = await page.evaluate(async () => {
      const c = document.querySelector('#world canvas')
      const readyMs = performance.now()
      const frame = () => new Promise(requestAnimationFrame)
      await new Promise((r) => setTimeout(r, 750))
      window.passes = { terrain: 0, boats: 0 }
      await new Promise((r) => setTimeout(r, 1000))
      const idle = { ...window.passes }
      const t = performance.now()
      for (let i = 0; i < 500; i++)
        c.dispatchEvent(
          new PointerEvent('pointermove', {
            clientX: (i * 113) % 1440,
            clientY: (i * 367) % 900,
            pointerType: 'mouse',
          }),
        )
      const hoverMs = performance.now() - t
      const stamps = [await frame()]
      window.passes = { terrain: 0, boats: 0 }
      for (let i = 0; i < 120; i++) {
        c.dispatchEvent(new WheelEvent('wheel', { deltaY: i < 60 ? -8 : 8, clientX: 720, clientY: 450 }))
        stamps.push(await frame())
      }
      const intervals = stamps
        .slice(1)
        .map((v, i) => v - stamps[i])
        .sort((a, b) => a - b)
      const seconds = (stamps.at(-1) - stamps[0]) / 1000
      return {
        readyMs,
        idle,
        hoverMs,
        zoom: window.passes,
        terrainHz: Math.round(window.passes.terrain / seconds),
        p95FrameMs: +intervals[113].toFixed(1),
      }
    })
    console.log(deviceScaleFactor + '×', metrics)
    await page.close()
  }
} finally {
  await browser.close()
}
