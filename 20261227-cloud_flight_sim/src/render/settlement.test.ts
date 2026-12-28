import { expect, test } from 'vitest';
import type { Island } from './islands.ts';
import { settle } from './settlement.ts';

const island: Island = { cell: [3, 5], x: 900, z: -400, radius: 1500, harbour: 1, kind: 'ridges' };
/** A cone, whose shore is where `radius` says, and which is steeper behind a coastal plain. */
const cone = async (points: [number, number][]) =>
  Float32Array.from(points, ([x, z]) => {
    const inland = island.radius - Math.hypot(x - island.x, z - island.z);
    return inland < 400 ? inland * 0.04 : 16 + (inland - 400) * 0.6;
  });

test('a village is the same every time, with houses on land and boats on water', async () => {
  const village = await settle(island, cone);
  expect(await settle(island, cone)).toEqual(village);
  const height = async ({ x, z }: { x: number; z: number }) => (await cone([[x, z]]))[0] ?? 0;
  const houses = village.props.filter(({ model }) => model === 'house' || model === 'longhouse');
  expect(houses.length).toBeGreaterThan(20);
  for (const house of houses) expect(await height(house)).toBeGreaterThan(2);
  expect(village.moored.length).toBeGreaterThan(5);
  for (const boat of village.moored) expect(await height(boat)).toBeLessThan(-0.8);
});

test('there is no village where the coast is a cliff', async () => {
  const cliff = async (points: [number, number][]) =>
    (await cone(points)).map((height) => (height > 0 ? height * 60 : height));
  const { props } = await settle(island, cliff);
  expect(props.filter(({ model }) => model !== 'lighthouse')).toEqual([]);
});
