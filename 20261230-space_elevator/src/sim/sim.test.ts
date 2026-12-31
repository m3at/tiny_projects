import { describe, expect, it } from 'vitest';
import { angle, normalize, type Vec3 } from '../linear/vec3.ts';
import { ARRIVAL, altitudeAt, DECK, DEPARTURE, dayAt, speedAt, sunlit } from './climb.ts';
import { EARTH_RADIUS, GEO_ALTITUDE, weight } from './earth.ts';
import { sunAndMoon } from './sky.ts';

const DEGREE = Math.PI / 180;
const eyeAt = (altitude: number): Vec3 => [0, EARTH_RADIUS + altitude, 0];

describe('weight', () => {
  it('is that of the equator at sea, of Mars and of the moon on the way, and none at the station', () => {
    expect(weight(0)).toBeCloseTo(9.76, 1);
    expect(weight(3.9e6)).toBeCloseTo(3.72, 1);
    expect(weight(8.9e6)).toBeCloseTo(1.62, 1);
    expect(Math.abs(weight(GEO_ALTITUDE))).toBeLessThan(1e-3);
  });
});

describe('climb', () => {
  it('leaves before dawn and arrives on the eighth day, before the midnight of the eclipse', () => {
    expect(altitudeAt(DEPARTURE)).toBe(DECK);
    expect(ARRIVAL).toBeGreaterThan(7);
    expect(ARRIVAL).toBeLessThan(7.9);
  });

  it('rests while the Earth hides the sun, and gets faster as weight fades', () => {
    expect(sunlit(1, altitudeAt(1))).toBe(false);
    expect(speedAt(1)).toBe(0);
    expect(speedAt(dayAt(3.5e6))).toBeGreaterThan(2 * speedAt(dayAt(2e5)));
  });

  it('finds the day of an altitude', () => {
    for (const altitude of [1e3, 1e5, 1e6, 2e7]) {
      expect(altitudeAt(dayAt(altitude)) / altitude).toBeCloseTo(1, 3);
    }
  });
});

describe('sky of March 2076', () => {
  it('has the sun in the east at dawn and above the ribbon at noon', () => {
    // Local mean time is some minutes off that of the sun.
    expect(angle(sunAndMoon(0.255, eyeAt(0)).sun, [1, 0, 0])).toBeLessThan(4 * DEGREE);
    expect(angle(sunAndMoon(0.505, eyeAt(0)).sun, [0, 1, 0])).toBeLessThan(4 * DEGREE);
  });

  it('has the sun behind the Earth, and a full moon on the other side, on the last midnight', () => {
    const { sun, moon } = sunAndMoon(8.005, eyeAt(GEO_ALTITUDE));
    expect(angle(sun, [0, -1, 0])).toBeLessThan(1 * DEGREE);
    expect(angle(moon, normalize([0, 1, 0]))).toBeLessThan(8 * DEGREE);
  });
});
