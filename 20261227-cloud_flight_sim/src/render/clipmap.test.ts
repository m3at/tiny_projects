import { readFileSync } from 'node:fs';
import { expect, test } from 'vitest';
import { brickSlot, Clipmap, wantedBricks } from './clipmap.ts';

test('wanted bricks fill every toroidal slot exactly once, anywhere in the world', () => {
  for (const [x, z] of [
    [0, 0],
    [-12345, 98765],
    [1e6, -1e6],
  ] as const) {
    expect(new Set(wantedBricks(x, z, 512).map(brickSlot)).size).toBe(256);
  }
});

/** Evaluates a constant defined as a product of numbers and other constants. */
function shaderConstant(file: string, name: string): number {
  const source = readFileSync(new URL(`../shaders/${file}`, import.meta.url), 'utf8');
  const value = source.match(new RegExp(`const ${name} = ([^;]+);`))?.[1];
  if (!value) throw new Error(`${name} not found in ${file}`);
  return value
    .split('*')
    .map((term) => term.trim())
    .reduce((product, t) => product * (/^\d/.test(t) ? Number(t) : shaderConstant(file, t)), 1);
}

test('the resident area covers the half extents the shaders assume', () => {
  const assumed = [
    { brick: 512, resident: shaderConstant('clouds.wgsl', 'CLIP_RESIDENT') },
    { brick: 128, resident: shaderConstant('terrain.wgsl', 'TERRAIN_RESIDENT') },
  ];
  for (const { brick, resident } of assumed) {
    for (let x = -2000; x < 2000; x += 37) {
      const columns = wantedBricks(x, 0, brick).map((b) => b.x);
      expect(Math.min(...columns) * brick).toBeLessThanOrEqual(x - resident);
      expect((Math.max(...columns) + 1) * brick).toBeGreaterThanOrEqual(x + resident);
    }
  }
});

test('a small move only asks for the bricks that entered', () => {
  const clipmap = new Clipmap(2, 100);
  expect(clipmap.advance(0, 0, 256).map((b) => b.length)).toEqual([256, 256]);
  expect(clipmap.advance(10, 0, 256).map((b) => b.length)).toEqual([0, 0]);
  expect(clipmap.advance(100, 0, 256).map((b) => b.length)).toEqual([16, 16]);
  clipmap.invalidate();
  expect(clipmap.advance(100, 0, 10).map((b) => b.length)).toEqual([10, 10]);
});
