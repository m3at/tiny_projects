import { expect, test } from 'vitest';
import { DESKTOP, MOBILE } from '../render/quality.ts';
import { AutoDetail } from './auto-detail.ts';

/** Plays frames for some seconds, of which every `late`th misses a refresh. */
function play(detail: AutoDetail, seconds: number, late = Number.POSITIVE_INFINITY, ms = 10) {
  for (let [t, i] = [0, 1]; t < seconds; i++) {
    const frame = i % late === 0 ? 1 / 30 : 1 / 60;
    detail.update(frame, ms, 2);
    t += frame;
  }
  return detail.scale;
}

test('late frames lower the resolution, whatever the GPU time says', () => {
  const detail = new AutoDetail(1, DESKTOP.budget);
  expect(play(detail, 60)).toBe(1);
  // A bad moment does not.
  expect(play(detail, 4, 10)).toBe(1);
  expect(play(detail, 8)).toBe(1);
  expect(play(detail, 13, 10)).toBeLessThan(0.9);
  expect(play(detail, 80, 10)).toBe(0.6);
});

test('detail comes back once frames are on time, ever more cautiously', () => {
  const detail = new AutoDetail(1, DESKTOP.budget);
  const recovery = () => {
    play(detail, 10, 10);
    let seconds = 0;
    for (; play(detail, 1) < 1 && seconds < 500; seconds++);
    return seconds;
  };
  const first = recovery();
  expect(first).toBeLessThan(60);
  expect(recovery()).toBeGreaterThan(first);
});

test('an idle GPU earns more than the normal resolution, within the limit of the display', () => {
  expect(play(new AutoDetail(1, DESKTOP.budget), 9, undefined, 4)).toBeGreaterThan(1.3);
  expect(play(new AutoDetail(1, DESKTOP.budget), 60, undefined, 1)).toBe(2);
});

test('returning to a hidden page counts for nothing', () => {
  const detail = new AutoDetail(1, DESKTOP.budget);
  for (let i = 0; i < 100; i++) detail.update(1, 30, 2);
  expect(detail.scale).toBe(1);
});

/**
 * Flies for some seconds through a view that takes `load(t)` ms at the normal resolution, measured like the
 * recorder does. Tells when the scale fell.
 */
function fly(detail: AutoDetail, seconds: number, load: (t: number) => number) {
  const falls: number[] = [];
  // Some of the time does not depend on the resolution.
  const cost = (t: number) => load(t) * (0.25 + 0.75 * detail.scale ** 2);
  let ms = cost(0);
  for (let t = 0; t < seconds; t += 1 / 60) {
    const noise = 1 + 0.05 * Math.sin(t * 97) * Math.sin(t * 31);
    ms += (cost(t) * noise - ms) * 0.05;
    const before = detail.scale;
    if (detail.update(1 / 60, ms, 2) && detail.scale < before) falls.push(t);
  }
  return falls;
}

test('a demanding view lowers the resolution at once, and an easy one brings it back', () => {
  const detail = new AutoDetail(1, DESKTOP.budget);
  const falls = fly(detail, 30, (t) => (t < 2 ? 10 : 16));
  expect(falls[0]).toBeLessThan(2.4);
  expect(detail.scale).toBeLessThan(0.93);
  expect(detail.scale).toBeGreaterThan(0.75);
  fly(detail, 8, () => 9);
  expect(detail.scale).toBe(1);
});

test('the resolution never swings in an unchanging view', () => {
  for (let load = 7; load < 30; load += 0.25) {
    const detail = new AutoDetail(1, DESKTOP.budget);
    fly(detail, 10, () => load);
    expect(
      fly(detail, 300, () => load),
      `${load} ms`,
    ).toEqual([]);
  }
});

test('a browser that shows 30 frames per second to save power costs no detail', () => {
  const detail = new AutoDetail(1, MOBILE.budget);
  carry(detail, 5, 60, () => 0.9);
  carry(detail, 40, 30, () => 0.9);
  expect(detail.scale).toBe(1);
  carry(detail, 200, 30, () => 0.9);
  expect(detail.scale).toBe(1);
  expect(detail.exhausted).toBe(false);
  // Late frames count again once the browser stops that.
  carry(detail, 20, 60, () => 0.9);
  carry(detail, 30, 60, () => 1.6);
  expect(detail.scale).toBeLessThan(0.95);
});

test('a phone that is late even at the lowest resolution needs other means', () => {
  const detail = new AutoDetail(1, MOBILE.budget);
  carry(detail, 30, 60, () => 6);
  expect(detail.exhausted).toBe(true);
  // Even if less resolution does not help at all.
  const slower = new AutoDetail(1, MOBILE.budget);
  for (let t = 0; t < 30; t += 0.05) slower.update(0.05, 13, MOBILE.density.scene);
  expect(slower.exhausted).toBe(true);
});

/** Seconds that a phone's GPU takes for a frame `load(t)` times the normal one, on a screen of `hertz`. */
function carry(detail: AutoDetail, seconds: number, hertz: number, load: (t: number) => number) {
  let [late, frames] = [0, 0];
  for (let t = 0; t < seconds; ) {
    const work = 0.012 * load(t) * (0.3 + 0.7 * detail.scale ** 2);
    const refreshes = Math.max(Math.ceil(work * hertz), Math.ceil((MOBILE.pause / 1000) * hertz));
    // Its governor lets every frame take most of the time there is.
    detail.update(refreshes / hertz, Math.max(work * 1000, 13), MOBILE.density.scene);
    t += refreshes / hertz;
    frames++;
    if (refreshes / hertz > 1 / 55) late++;
  }
  return late / frames;
}

test('a phone that gets hot loses detail until it is on time again, and wins it back once it has cooled down', () => {
  for (const hertz of [60, 90, 120]) {
    const detail = new AutoDetail(1, MOBILE.budget);
    expect(carry(detail, 60, hertz, () => 0.9)).toBe(0);
    expect(detail.scale).toBe(1);
    carry(detail, 30, hertz, () => 1.6);
    expect(detail.scale).toBeLessThan(0.95);
    expect(carry(detail, 300, hertz, () => 1.6)).toBeLessThan(0.08);
    carry(detail, 500, hertz, () => 0.9);
    expect(detail.scale).toBe(1);
  }
});
