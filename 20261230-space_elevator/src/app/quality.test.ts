import { expect, it } from 'vitest';
import { Quality } from './quality.ts';

const ON_TIME = 1 / 60;
const LATE = 1 / 30;

/** The scale after some seconds, on a card that keeps up only to a certain scale. */
function run(quality: Quality, seconds: number, keepsUpTo: number, ms = 13) {
  for (let t = 0; t < seconds; ) {
    const dt = quality.scale > keepsUpTo ? LATE : ON_TIME;
    quality.update(dt, ms);
    t += dt;
  }
  return quality.scale;
}

it('keeps its resolution while images are on time, however long the card seems to take', () => {
  expect(run(new Quality(), 60, 1, 14.4)).toBe(0.64);
  expect(run(new Quality(), 60, 1, 12)).toBe(0.75);
});

it('goes down until images are on time, and stays there', () => {
  const quality = new Quality();
  expect(run(quality, 15, 0.5)).toBe(0.47);
  expect(run(quality, 15, 0.5)).toBe(0.47);
});

it('tries again later, as the next scene may be easier', () => {
  const quality = new Quality();
  run(quality, 15, 0.5);
  expect(run(quality, 60, 1)).toBe(0.75);
});

it('does not mind a single late image, such as after a cut', () => {
  const quality = new Quality();
  run(quality, 60, 1);
  quality.update(0.1, 13);
  expect(run(quality, 5, 1)).toBe(0.75);
});

it('soon gives up what turns out to be too much', () => {
  const quality = new Quality();
  run(quality, 15, 0.5);
  let late = 0;
  for (let t = 0; t < 600; ) {
    const dt = quality.scale > 0.5 ? LATE : ON_TIME;
    if (dt === LATE) late++;
    quality.update(dt, 12);
    t += dt;
  }
  // A handful for each of a few attempts in ten minutes.
  expect(late).toBeLessThan(30);
  expect(quality.scale).toBe(0.47);
});
