/**
 * Lays moments of the film side by side: one row per scene, from the running dev server.
 *
 *   node tools/sheet.ts [--at 0.1,0.5,0.9] [--name sheet] [--width 640] [scene ...]
 */
import { execFileSync } from 'node:child_process';
import { mkdir, rm } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import { close, launch, openJourney } from './browser.ts';

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    at: { type: 'string', default: '0.1,0.5,0.9' },
    name: { type: 'string', default: 'sheet' },
    width: { type: 'string', default: '640' },
    frames: { type: 'string', default: '24' },
    url: { type: 'string', default: 'http://localhost:5190/' },
  },
});
const WORKERS = 2;
const moments = values.at.split(',').map(Number);
const parts = `shots/${values.name}-parts`;
await mkdir(parts, { recursive: true });

async function open() {
  const browser = await launch();
  const page = await browser.newPage();
  await page.setViewport({ width: 1280, height: 720 });
  await openJourney(page, values.url).catch(async (error) => {
    await close(browser);
    throw error;
  });
  return { browser, page };
}

const pages = await Promise.all(Array.from({ length: WORKERS }, open));
try {
  const [first] = pages;
  const all = (await first?.page.evaluate('sim.SHOTS.map((s) => s.id)')) as string[];
  const scenes = positionals.length ? positionals : all;
  const queue = scenes.flatMap((scene, row) =>
    moments.map((t, column) => ({ scene, t, row, column })),
  );
  await Promise.all(
    pages.map(async ({ page }) => {
      for (let next = queue.shift(); next; next = queue.shift()) {
        const { scene, t, row, column } = next;
        await page.evaluate(`sim.shoot(${JSON.stringify({ scene, t })}, ${Number(values.frames)})`);
        const id = String(row * moments.length + column).padStart(3, '0');
        await page.screenshot({ path: `${parts}/${id}.jpg`, type: 'jpeg', quality: 92 });
      }
    }),
  );
  const grid = `scale=${values.width}:-1,tile=${moments.length}x${scenes.length}:padding=4`;
  execFileSync('ffmpeg', [
    '-y',
    '-loglevel',
    'error',
    '-i',
    `${parts}/%03d.jpg`,
    '-vf',
    grid,
    `shots/${values.name}.png`,
  ]);
  console.log(scenes.map((scene, i) => `${i + 1} ${scene}`).join(', '));
} finally {
  await Promise.all(pages.map(({ browser }) => close(browser)));
  await rm(parts, { recursive: true });
}
process.exit();
