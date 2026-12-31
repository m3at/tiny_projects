import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { expect, test } from 'vitest';
import { decode, STRIDE } from './asset.ts';
import { FLEET, sailing } from './fleet.ts';
import { apply, type Matrix } from './matrix.ts';
import { HINGES, petalShapes } from './petals.ts';

type Point = { r: number; y: number };

/** All corners of a part where it was modelled, as distance from the ribbon and height above the asset's origin. */
function corners(asset: string, name: string): Point[] {
  const file = readFileSync(new URL(`../../assets/things/${asset}.bin`, import.meta.url));
  const plain = gunzipSync(file);
  const { parts } = decode(
    plain.buffer.slice(plain.byteOffset, plain.byteOffset + plain.byteLength),
  );
  const part = parts.find((p) => p.name === name);
  if (!part) throw new Error(`${asset} has no part ${name}`);
  const words = new Uint16Array(part.vertexData);
  const at = (i: number, k: 0 | 1 | 2) =>
    part.low[k] + ((words[(i * STRIDE) / 2 + k] ?? 0) / 65535) * part.size[k];
  return part.instances.flatMap((m: Matrix) =>
    Array.from({ length: part.vertices }, (_, i) => {
      const [x, y, z] = apply(m, [at(i, 0), at(i, 1), at(i, 2)]);
      return { r: Math.hypot(x, z), y };
    }),
  );
}
const widest = (points: Point[]) => points.reduce((most, { r }) => Math.max(most, r), 0);
const narrowest = (points: Point[]) =>
  points.reduce((least, { r }) => Math.min(least, r), Infinity);

test('an arriving climber passes through the cage of the station, and its arms meet the eave', () => {
  const shell = widest(corners('climber', 'shell'));
  expect(narrowest(corners('station', 'cage'))).toBeGreaterThan(shell + 1);
  expect(narrowest(corners('station', 'berth'))).toBeGreaterThan(shell + 1);
  // The arms hold on to it without going into it.
  const arms = corners('station', 'arms');
  const pads = arms.filter(({ r }) => r < shell + 0.1);
  expect(narrowest(arms)).toBeGreaterThan(shell);
  expect(pads.length).toBeGreaterThan(0);
  const eave = corners('climber', 'shell').filter(({ r }) => r > shell - 0.05);
  const middle = pads.reduce((sum, { y }) => sum + y, 0) / pads.length;
  expect(eave.some(({ y }) => y < middle) && eave.some(({ y }) => y > middle)).toBe(true);
});

/** Where the tip of a mast is, from the axis and above the hinges: the end of an arc, as in petals.wgsl. */
function tip([elevation = 0, , , curve = 0]: readonly number[]) {
  const steps = 200;
  let [r, y] = [2.9, 0];
  for (let i = 0; i < steps; i++) {
    const e = elevation + (curve * (i + 0.5)) / steps;
    r += (Math.cos(e) * 60) / steps;
    y += (Math.sin(e) * 60) / steps;
  }
  return { r, y };
}

test('folded petals fit into the tower of the port and into the hub of the station', () => {
  for (const shape of petalShapes(0, [0, 1, 0], -1)) {
    const { r, y } = tip(shape);
    expect(shape[1]).toBe(1);
    expect(Math.abs(r)).toBeLessThan(3);
    // The mast of the hub, around the folded flower, ends 112 m above the floor.
    expect(HINGES + y).toBeLessThan(112);
  }
});

test('open petals leave the view from the lounge free and turn towards the sun', () => {
  for (const sun of [
    [0, 1, 0],
    [1, 0.05, 0],
    [-0.8, 0.6, 0],
  ] as const) {
    const shapes = petalShapes(1, [...sun], -1);
    for (const shape of shapes) {
      expect(shape[1]).toBe(0);
      expect(tip(shape).y).toBeGreaterThan(10);
      expect(Math.abs(shape[2])).toBeLessThanOrEqual(0.75);
    }
  }
  // Without a sun above the horizon, they lie flat.
  for (const shape of petalShapes(1, [1, -0.9, 0], -0.5)) expect(shape[2]).toBe(0);
});

test('fishermen never sail through the port', () => {
  for (let hour = 0; hour < 24 * 9; hour += 0.02) {
    const nearest = Math.min(...sailing(hour * 3600).map(({ at }) => Math.hypot(at[0], at[2])));
    expect(nearest).toBeGreaterThan(215);
  }
  expect(FLEET.length).toBeLessThanOrEqual(25);
});
