/**
 * Flies through the places that are hardest to draw, one after the other, in the running dev server, and
 * tells how evenly the frames came. Nothing else should use the GPU meanwhile.
 *
 *   node tools/tour.ts [--chrome] [--fullscreen] [--inside] [--aircraft propeller,scooper] [--legs canyon,hall] [--seconds 6] [--url ...] [--out dir]
 */
import { mkdir } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import puppeteer from 'puppeteer-core';
import type { Settings } from '../src/app/settings.ts';

type Leg = {
  at: [number, number, number];
  heading: number;
  settings: Partial<Settings>;
  /** A key to hold for the second half. */
  key?: 'KeyA' | 'KeyD' | 'KeyS' | 'KeyW';
};

const LEGS: Record<string, Leg> = {
  // Down onto the water, for those that can land on it, and otherwise just above.
  sea: { at: [0, 14, 0], heading: 0.6, settings: { hour: 10, weather: 'fair' }, key: 'KeyW' },
  dawn: {
    at: [0, 1500, 0],
    heading: -0.9,
    settings: { hour: 5.7, weather: 'broken' },
    key: 'KeyD',
  },
  karst: { at: [9068, 90, -7142], heading: 2.96, settings: { hour: 9, weather: 'fair' } },
  // Through the arch at its edge, and the gulls in front of it.
  gate: { at: [8561, 42, -7181], heading: 0.72, settings: { hour: 9, weather: 'fair' } },
  canyon: { at: [-9000, 130, -7600], heading: -2.3, settings: { hour: 10, weather: 'fair' } },
  volcano: {
    at: [-15600, 2300, -13400],
    heading: -0.6,
    settings: { hour: 16.5, weather: 'towering' },
  },
  wall: {
    at: [0, 1500, 30000],
    heading: 0,
    settings: { hour: 14, weather: 'tempest' },
    key: 'KeyA',
  },
  hall: { at: [13800, 900, 0], heading: 0, settings: { hour: 14, weather: 'tempest' } },
  eye: { at: [0, 2500, 2500], heading: 0, settings: { hour: 14, weather: 'tempest' }, key: 'KeyD' },
  // A village across its bay.
  night: {
    at: [7200, 150, 4165],
    heading: 5.04,
    settings: { hour: 22.5, weather: 'broken' },
    key: 'KeyA',
  },
  // Along the shore over the roofs, with the most trees and lamps in view.
  village: { at: [-9200, 100, -2760], heading: 0.27, settings: { hour: 21, weather: 'fair' } },
  // Between the boats at anchor towards another.
  harbour: { at: [23020, 70, -3940], heading: 5.61, settings: { hour: 20.5, weather: 'fair' } },
};
/** Seconds after arriving that do not count, as everything around is drawn from scratch. */
const ARRIVAL = 1.5;

const { values } = parseArgs({
  options: {
    chrome: { type: 'boolean', default: false },
    fullscreen: { type: 'boolean', default: false },
    /** The view from the cockpit. */
    inside: { type: 'boolean', default: false },
    aircraft: { type: 'string', default: 'propeller,seaplane,scooper,jet' },
    legs: { type: 'string', default: Object.keys(LEGS).join() },
    seconds: { type: 'string', default: '6' },
    url: { type: 'string', default: 'http://localhost:5180/' },
    out: { type: 'string' },
  },
});
const seconds = Number(values.seconds);
const wait = (s: number) => new Promise((resolve) => setTimeout(resolve, s * 1000));

const browser = values.chrome
  ? await puppeteer.launch({
      executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
      headless: false,
      defaultViewport: null,
      args: [values.fullscreen ? '--start-fullscreen' : '--window-size=1470,920'],
    })
  : await puppeteer.launch({
      browser: 'firefox',
      executablePath: '/Applications/Firefox.app/Contents/MacOS/firefox',
      headless: false,
      defaultViewport: null,
      args: values.fullscreen ? ['--kiosk'] : ['--width=1470', '--height=920'],
    });
try {
  if (values.out) await mkdir(values.out, { recursive: true });
  for (const aircraft of values.aircraft.split(',')) {
    const page = await browser.newPage();
    page.on('pageerror', (error) => console.log(String(error)));
    await page.goto(`${values.url}?aircraft=${aircraft}&sound=off`);
    await page.bringToFront();
    await page.waitForFunction('window.sim', { timeout: 30_000 });
    if (values.inside) await page.keyboard.press('KeyC');
    await page.evaluate(`{
      window.tour = [];
      const note = (now) => { tour.push([now, sim.measure()]); requestAnimationFrame(note); };
      requestAnimationFrame(note);
    }`);
    for (const name of values.legs.split(',')) {
      const leg = LEGS[name];
      if (!leg) throw new Error(`No leg is called ${name}`);
      const { at, heading, settings, key } = leg;
      await page.evaluate(
        `sim.visit(${JSON.stringify(at)}, ${heading}, ${JSON.stringify(settings)})`,
      );
      await wait(ARRIVAL);
      await page.evaluate('tour.length = 0');
      await wait(seconds / 2);
      if (key) await page.keyboard.down(key);
      await wait(seconds / 2);
      const frames = (await page.evaluate('tour')) as [
        number,
        { gpu: number; resolution: string },
      ][];
      if (key) await page.keyboard.up(key);
      if (values.out) {
        await page.screenshot({ path: `${values.out}/${aircraft}-${name}.png` as `${string}.png` });
      }
      const gaps = frames.slice(1).map(([now], i) => now - (frames[i]?.[0] ?? now));
      const missed = gaps.reduce(
        (sum, ms) => sum + Math.max(Math.round((ms * 60) / 1000) - 1, 0),
        0,
      );
      const gpu = frames.reduce((sum, [, m]) => sum + m.gpu, 0) / frames.length;
      const resolutions = frames
        .map(([, m]) => m.resolution)
        .filter((r, i, all) => r !== all[i - 1]);
      console.log(
        `${aircraft} ${name}: ${missed} of ${gaps.length + missed} frames missed, longest ${Math.max(...gaps).toFixed(0)} ms, GPU ${gpu.toFixed(1)} ms at ${resolutions.join(' then ')}`,
      );
    }
    await page.close();
  }
} finally {
  await browser.close();
}
