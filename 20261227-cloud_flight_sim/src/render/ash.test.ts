import { expect, test } from 'vitest';
import { airIn } from './ash.ts';

const WIND = 10;

test('the air over the crater is hot and rough, and calm beside it', () => {
  const { turbulence, updraught } = airIn(0, 0, 300, WIND);
  expect(turbulence).toBeGreaterThan(0.8);
  expect(updraught).toBeGreaterThan(15);
  expect(airIn(0, 1500, 300, WIND)).toEqual({ turbulence: 0, updraught: 0 });
  expect(airIn(-1500, 0, 300, WIND)).toEqual({ turbulence: 0, updraught: 0 });
});

test('the plume bends over and calms downwind', () => {
  // Under the bend there is nothing, and in it little lift is left.
  expect(airIn(8000, 0, 1000, WIND).turbulence).toBe(0);
  const far = airIn(8000, 0, 3100, WIND);
  expect(far.turbulence).toBeGreaterThan(0.3);
  expect(far.turbulence).toBeLessThan(0.6);
  expect(far.updraught).toBeLessThan(2);
});
