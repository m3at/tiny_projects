/**
 * Captures screenshots and GPU timings from the running dev server.
 *
 *   node tools/shot.ts [--firefox] [--size 1280x800] [--out dir] name '{"y":1200}' [name '{...}']...
 */
import { mkdir } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import puppeteer from 'puppeteer-core';

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    firefox: { type: 'boolean', default: false },
    size: { type: 'string', default: '1280x800' },
    out: { type: 'string', default: 'shots' },
    url: { type: 'string', default: 'http://localhost:5180/' },
    frames: { type: 'string', default: '48' },
  },
});
const [width = 1280, height = 800] = values.size.split('x').map(Number);

const browser = values.firefox
  ? // WebGPU has no adapter in headless Firefox, so this opens a window.
    await puppeteer.launch({
      browser: 'firefox',
      executablePath: '/Applications/Firefox.app/Contents/MacOS/firefox',
      headless: false,
    })
  : await puppeteer.launch({
      executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
      args: [
        '--enable-unsafe-webgpu',
        '--use-angle=metal',
        '--enable-features=WebGPUDeveloperFeatures',
      ],
    });
try {
  await mkdir(values.out, { recursive: true });
  const page = await browser.newPage();
  const seen = new Set<string>();
  page.on('console', (m) => {
    const line = `[${m.type()}] ${m.text().slice(0, 1500)}`;
    if (m.type() !== 'debug' && !seen.has(line)) console.log(line);
    seen.add(line);
  });
  await page.setViewport({ width, height, deviceScaleFactor: 1 });
  const failed = new Promise<never>((_, reject) => {
    page.once('pageerror', reject);
    page.on('response', (r) => r.status() >= 500 && reject(new Error(`${r.status()} ${r.url()}`)));
  });
  await page.goto(values.url);
  await Promise.race([page.waitForFunction('window.sim', { timeout: 15_000 }), failed]);
  for (let i = 0; i < positionals.length; i += 2) {
    const [name, json = '{}'] = positionals.slice(i, i + 2);
    const timings = (await page.evaluate(`sim.shoot(${json}, ${Number(values.frames)})`)) as Record<
      string,
      number
    >;
    await page.screenshot({ path: `${values.out}/${name}.png` as `${string}.png` });
    const total = Object.values(timings).reduce((a, b) => a + b, 0);
    const parts = Object.entries(timings).map(([k, v]) => `${k} ${v.toFixed(2)}`);
    console.log(`${name}: ${total.toFixed(2)} ms  (${parts.join(', ')})`);
  }
} finally {
  await browser.close();
}
