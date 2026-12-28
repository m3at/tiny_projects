import { expect, test } from 'vitest';
import { WEATHER } from '../app/settings.ts';
import { SOUND } from '../sim/flight.ts';
import { BOLT_SEGMENTS, Lightning, stormCells } from './storm.ts';

const { coverage, storm } = WEATHER.towering;

/** Deterministic numbers in [0, 1). */
function lehmer(seed: number) {
  let state = seed;
  return () => {
    state = (state * 48271) % 2147483647;
    return state / 2147483647;
  };
}

test('only storms rain', () => {
  const raining = (weather: { coverage: number; storm: number }) =>
    stormCells(0, 0, weather.coverage, weather.storm).filter((cell) => cell.rain > 0).length;
  expect(raining(WEATHER.fair)).toBe(0);
  expect(raining(WEATHER.towering)).toBeGreaterThan(raining(WEATHER.broken));
});

test('cells do not depend on where they are seen from', () => {
  const cell = stormCells(0, 0, coverage, storm).find((c) => Math.hypot(c.x, c.z) < 9000);
  expect(stormCells(7000, -7000, coverage, storm)).toContainEqual(cell);
});

test('lightning never flashes more than three times in a second', () => {
  const lightning = new Lightning(lehmer(7));
  const cells = stormCells(0, 0, coverage, storm);
  const dt = 1 / 60;
  const peaks: number[] = [];
  let [before, level, brightest, longest] = [0, 0, 0, 0];
  for (let time = 0; time < 1800; time += dt) {
    lightning.update(cells, [0, 1000, 0], [0, 0, -1], storm, dt);
    const next = lightning.flash?.brightness ?? 0;
    if (level > before && level >= next) peaks.push(time);
    [before, level] = [level, next];
    brightest = Math.max(brightest, next);
    longest = Math.max(longest, lightning.bolt.length);
  }
  expect(brightest).toBeLessThan(1.6);
  expect(longest).toBeLessThanOrEqual(BOLT_SEGMENTS);
  expect(peaks.length).toBeGreaterThan(200);
  for (const [i, time] of peaks.entries()) {
    expect((peaks[i + 3] ?? Infinity) - time).toBeGreaterThan(1);
  }
});

/** Times at which something is at its brightest before it dims again, by place and for all of them together. */
function flashes(
  seconds: number,
  dt: () => number,
  step: (lightning: Lightning, dt: number) => void,
) {
  const lightning = new Lightning(lehmer(11));
  const levels = new Map<string, { level: number; rising: boolean }>();
  const places: number[] = [];
  const together: number[] = [];
  for (let time = 0; time < seconds; ) {
    const passed = dt();
    time += passed;
    step(lightning, passed);
    const { glows, flash } = lightning;
    const lit = new Map(glows.map(({ at, brightness }) => [at.join(), brightness]));
    lit.set('all', flash?.brightness ?? 0);
    for (const key of new Set([...levels.keys(), ...lit.keys()])) {
      const { level, rising } = levels.get(key) ?? { level: 0, rising: false };
      const next = lit.get(key) ?? 0;
      if (rising && next < level) (key === 'all' ? together : places).push(time);
      if (next === 0) levels.delete(key);
      else levels.set(key, { level: next, rising: next > level || (rising && next === level) });
    }
  }
  return { places, together };
}

test('the great storm never flashes more than three times in a second, wherever it does', () => {
  const cells = stormCells(0, 0, coverage, storm);
  const random = lehmer(5);
  // Frames of uneven length, and a pilot who keeps switching between this weather and another.
  const dt = () => (random() < 0.1 ? 1 / 20 : 1 / 60);
  let time = 0;
  const { places, together } = flashes(2400, dt, (lightning, passed) => {
    time += passed;
    const tempest = time % 47 < 40 ? ([30000, 0] as const) : undefined;
    lightning.update(cells, [0, 1500, 0], [1, 0, 0], storm, passed, tempest);
  });
  for (const peaks of [places, together]) {
    expect(peaks.length).toBeGreaterThan(1000);
    for (const [i, start] of peaks.entries()) {
      expect((peaks[i + 3] ?? Infinity) - start).toBeGreaterThan(1);
    }
  }
});

test('thunder follows the flash at the speed of sound, wherever the listener has got to', () => {
  const cell = { x: 0, z: 0, base: 800, radius: 900, tower: 2000, rain: 1 };
  /** Seconds until the first and the last of it, for a listener moving away from it at `speed`. */
  const listen = (from: number, speed: number) => {
    const lightning = new Lightning(lehmer(3));
    lightning.strike(cell, true);
    const times: number[] = [];
    for (let t = 0; t < 60; t += 1 / 60) {
      lightning.update([], [from + speed * t, 1000, 0], [0, 0, -1], 0, 1 / 60);
      times.push(...lightning.heard.map(() => t));
    }
    return times;
  };
  const still = listen(6000, 0);
  expect(still[0]).toBeGreaterThan(5000 / SOUND);
  expect(still[0]).toBeLessThan(6500 / SOUND);
  // It rolls, since the far end of the channel is heard later.
  expect((still.at(-1) ?? 0) - (still[0] ?? 0)).toBeGreaterThan(1);
  expect(listen(6000, -300)[0]).toBeLessThan(12);
  expect(listen(6000, 400)).toEqual([]);
});
