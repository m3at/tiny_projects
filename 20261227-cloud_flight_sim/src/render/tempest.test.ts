import { expect, test } from 'vitest';
import type { Vec3 } from '../linear/vec3.ts';
import { TEMPEST, Tempest } from './tempest.ts';

const APPROACH = 25000;

test('the way in leads through calm air, the wall, and into the eye', () => {
  const tempest = new Tempest();
  expect(tempest.conditions([0, 0], 1500).turbulence).toBe(0);
  tempest.placeAhead([0, 0], [0, 0, -200]);
  tempest.advance(0, true, true);
  const at = (z: number, altitude = 1500) => tempest.conditions([0, -z], altitude);
  const centre = APPROACH + TEMPEST.wall;

  expect(at(0)).toMatchObject({ turbulence: 0, updraught: 0, rain: 0, hail: 0 });
  const wall = at(APPROACH + 500);
  expect(wall.turbulence).toBeGreaterThan(0.8);
  expect(wall.updraught).toBeGreaterThan(10);
  expect(wall.rain).toBeGreaterThan(0.5);
  expect(at(centre - 14000).updraught).toBeLessThan(-3);
  const eye = at(centre);
  expect(eye).toMatchObject({ turbulence: 0, updraught: 0, rain: 0, hail: 0 });
  expect(eye.wind).toBeLessThan(0.1);
  // From above, one looks down on it unharmed.
  expect(at(APPROACH + 500, 20000)).toMatchObject({ turbulence: 0, updraught: 0, rain: 0 });

  for (let z = 0; z < 2 * centre; z += 500) {
    for (let altitude = 0; altitude < 20000; altitude += 1000) {
      const { wind, turbulence, rain, hail } = at(z, altitude);
      for (const strength of [wind, turbulence, rain, hail]) {
        expect(strength).toBeGreaterThanOrEqual(0);
        expect(strength).toBeLessThanOrEqual(1);
      }
    }
  }
});

test('whoever leaves it far behind finds it ahead again', () => {
  const tempest = new Tempest();
  const south: Vec3 = [0, 0, 200];
  tempest.placeAhead([0, 0], south);
  tempest.advance(0, true, true);
  const first = tempest.centre;
  tempest.placeAhead([0, 200000], south);
  expect(tempest.centre).toBe(first);
  tempest.placeAhead([0, 230000], south);
  expect(tempest.centre?.[1]).toBeGreaterThan(230000);
  expect(tempest.presence).toBe(0);
});

test('a waterspout shakes and lifts whoever flies through it', () => {
  const tempest = new Tempest();
  tempest.place([0, 0], 1);
  tempest.advance(0, true, true);
  const [spout] = tempest.spouts;
  if (!spout) throw new Error('there is none');
  const [x, z] = spout.foot;
  const within = tempest.conditions([x, z], 100);
  expect(within.turbulence).toBeGreaterThan(0.95);
  const beside = tempest.conditions([x + 8 * spout.radius, z], 100);
  expect(within.updraught - beside.updraught).toBeGreaterThan(20);
  // The rope leans, so that high up it is no longer above the foot.
  const high = 0.7 * spout.height;
  const [dx, dz] = spout.lean.map((l) => l * 0.49) as [number, number];
  expect(tempest.conditions([x + dx, z + dz], high).turbulence).toBeGreaterThan(0.95);
});
