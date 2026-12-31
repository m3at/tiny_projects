import { describe, expect, it } from 'vitest';
import { EARTH_RADIUS, GEO_ALTITUDE, seaLevel } from '../sim/earth.ts';
import { indexAt, pictureAt, startOf } from './film.ts';
import { LENGTH, SHOTS } from './shots.ts';

const times = Array.from({ length: Math.floor(LENGTH) }, (_, i) => i);

describe('film', () => {
  it('lasts about as long as the opening promises', () => {
    expect(LENGTH / 60).toBeGreaterThan(11.5);
    expect(LENGTH / 60).toBeLessThan(12.5);
  });

  it('never goes back in time, nor down', () => {
    for (const time of times.slice(1)) {
      const [before, now] = [pictureAt(time - 1), pictureAt(time)];
      expect(now.days, now.shot.id).toBeGreaterThanOrEqual(before.days - 1e-9);
      expect(now.climber).toBeGreaterThanOrEqual(before.climber - 1);
      expect(now.climber).toBeLessThanOrEqual(GEO_ALTITUDE);
    }
  });

  it('keeps the camera above the sea and its directions sound', () => {
    for (const time of times) {
      const { view, shot } = pictureAt(time);
      const [x, y, z] = view.eye;
      const away = Math.min(Math.hypot(x, z), EARTH_RADIUS);
      expect(y - seaLevel(away), shot.id).toBeGreaterThan(1);
      expect(Math.hypot(...view.forward), shot.id).toBeCloseTo(1, 6);
      expect(view.fov, shot.id).toBeGreaterThan(0.2);
    }
  });

  it('shows words only while their scene lasts', () => {
    for (const { id, seconds, words = [] } of SHOTS) {
      for (const { at, lasts = 6.5 } of words) expect(at + lasts, id).toBeLessThan(seconds);
    }
  });

  it('finds scenes by time', () => {
    for (const [i] of SHOTS.entries()) expect(indexAt(startOf(i) + 0.01)).toBe(i);
  });
});
