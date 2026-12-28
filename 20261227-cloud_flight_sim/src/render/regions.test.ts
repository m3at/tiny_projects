import { expect, test } from 'vitest';
import type { Vec3 } from '../linear/vec3.ts';
import { partition, type Region, regionOf } from './regions.ts';

const view = {
  position: [0, 100, 0] as Vec3,
  right: [1, 0, 0] as Vec3,
  up: [0, 1, 0] as Vec3,
  forward: [0, 0, -1] as Vec3,
  fov: Math.PI / 2,
};
const extent = [50, 50, 50] as const;

test('a region holds its box, and none is behind the camera', () => {
  const [left, top, right, bottom] = regionOf(view, 2, {
    at: [500, 0, -1000],
    extent,
  }) as Region;
  // The middle of the box is a quarter to the right in units of half the height, a tenth below the horizon.
  expect(left).toBeLessThan(0.625 - 0.0125);
  expect(right).toBeGreaterThan(0.625 + 0.0125);
  expect(top).toBeLessThan(0.525);
  expect(bottom).toBeGreaterThan(0.575);
  expect(right - left).toBeLessThan(0.1);
  expect(regionOf(view, 2, { at: [0, 0, 1000], extent })).toBeUndefined();
  // Around the camera.
  expect(regionOf(view, 2, { at: [0, 100, -30], extent })).toEqual([0, 0, 1, 1]);
  // Partly behind, but all of it out of view.
  expect(regionOf(view, 2, { at: [400, 0, 0], extent })).toBeUndefined();
});

test('parts cover every pixel once, those of the regions as such', () => {
  const [width, height] = [40, 30];
  const regions: Region[] = [
    [0.1, 0.2, 0.5, 0.6],
    [0.4, 0.5, 1, 0.8],
  ];
  const seen: number[] = Array(width * height).fill(0);
  for (const { within, at } of partition(regions, width, height)) {
    for (let y = at[1]; y < at[3]; y++) {
      for (let x = at[0]; x < at[2]; x++) {
        seen[y * width + x] = (seen[y * width + x] ?? 0) + (within ? 2 : 1);
      }
    }
  }
  const inside = (x: number, y: number) =>
    (x >= 4 && x < 20 && y >= 6 && y < 18) || (x >= 16 && y >= 15 && y < 24);
  expect(seen).toEqual(seen.map((_, i) => (inside(i % width, Math.floor(i / width)) ? 2 : 1)));
});
