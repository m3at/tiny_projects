/**
 * Takes pictures from the running dev server, and prints GPU timings.
 *
 *   node tools/shot.ts [--firefox] [--size 1280x720] [--out shots] [--frames 60] [--url http://localhost:5190/] name '{"eye":[30,5,60]}' ...
 *
 * `Pose` in src/app/dev-tools.ts lists what a pose can have.
 */
import { mkdir } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import { close, launch, openJourney } from './browser.ts';

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    firefox: { type: 'boolean', default: false },
    size: { type: 'string', default: '1280x720' },
    out: { type: 'string', default: 'shots' },
    url: { type: 'string', default: 'http://localhost:5190/' },
    frames: { type: 'string', default: '60' },
  },
});
const [width = 1280, height = 720] = values.size.split('x').map(Number);

const browser = await launch(values.firefox);
try {
  await mkdir(values.out, { recursive: true });
  const page = await browser.newPage();
  await page.setViewport({ width, height, deviceScaleFactor: 1 });
  const { broken } = await openJourney(page, values.url);
  for (let i = 0; i < positionals.length; i += 2) {
    const [name, json = '{}'] = positionals.slice(i, i + 2);
    const timings = (await Promise.race([
      page.evaluate(`sim.shoot(${json}, ${Number(values.frames)})`),
      broken,
    ])) as Record<string, number>;
    await page.screenshot({ path: `${values.out}/${name}.png` as `${string}.png` });
    const { stops, ...passes } = timings;
    const total = Object.values(passes).reduce((a, b) => a + b, 0);
    const parts = Object.entries(passes).map(([k, v]) => `${k} ${v.toFixed(2)}`);
    console.log(
      `${name}: ${total.toFixed(1)} ms (${parts.join(', ')}), exposure 2^${stops?.toFixed(1)}`,
    );
  }
} finally {
  await close(browser);
}
process.exit();
