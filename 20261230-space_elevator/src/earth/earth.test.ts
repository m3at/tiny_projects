import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { SHOTS } from '../film/shots.ts';
import { climateImage } from './climate.ts';
import {
  bend,
  EARTH_KM,
  KINDS,
  type Position,
  RIM_KM,
  STEPS,
  toMap,
  unbend,
  unpack,
} from './geography.ts';
import { CALM, GROWN } from './heroes.ts';
import { SIZES, SMALL_SIZES, WEATHER_TILES } from './layers.ts';
import { FILMED, placeOf } from './meteors.ts';
import { horizonOf, VILLAGES } from './villages.ts';

const file = new URL('../../assets/earth/geography.bin', import.meta.url);
const geography = unpack(new Uint8Array(readFileSync(file)));

function inside([x, y]: Position, ring: Position[]) {
  let within = false;
  ring.forEach(([x1, y1], i) => {
    const [x0, y0] = ring.at(i - 1) as Position;
    if (y0 > y !== y1 > y && x < x0 + ((y - y0) / (y1 - y0)) * (x1 - x0)) within = !within;
  });
  return within;
}
const onLand = (longitude: number, latitude: number) =>
  geography.land.some((ring) => inside(toMap(longitude, latitude), ring));

describe('map', () => {
  it('has distances and directions from the anchor right', () => {
    expect(toMap(73.5, 0)).toEqual([0, 0]);
    const degree = (EARTH_KM * Math.PI) / 180;
    expect(toMap(74.5, 0)[0]).toBeCloseTo(degree, 6);
    expect(toMap(73.5, -30)[1]).toBeCloseTo(-30 * degree, 6);
    // Beyond the limb, everything lies on the rim.
    expect(Math.hypot(...toMap(-100, 10))).toBeCloseTo(RIM_KM, 6);
  });

  it('comes back from the bent plane, with steps as fine as promised', () => {
    for (const at of [
      [0, 0],
      [0.3, -2],
      [-140, 75],
      [6000, -8000],
    ] as Position[]) {
      const back = unbend(bend(at));
      expect(back[0]).toBeCloseTo(at[0], 6);
      expect(back[1]).toBeCloseTo(at[1], 6);
    }
    expect(unbend([1, 0])[0]).toBeLessThan(0.05);
    const rim = Math.asinh(RIM_KM / 100) * STEPS;
    expect(unbend([rim, 0])[0] - unbend([rim - 1, 0])[0]).toBeLessThan(5.5);
  });
});

describe('packed geography', () => {
  it('is complete', () => {
    const { land, lakes, reefs, rivers, regions, peaks, cities } = geography;
    expect(land.length).toBeGreaterThan(500);
    for (const list of [lakes, reefs, rivers, regions, peaks])
      expect(list.length).toBeGreaterThan(20);
    expect(cities.length).toBeGreaterThan(1000);
    expect(regions.every(({ kind, base, peak }) => KINDS[kind] && base < 7000 && peak < 9000)).toBe(
      true,
    );
    const all = [...land, ...lakes, ...reefs, ...rivers].flat();
    expect(all.every((at) => Math.hypot(...at) < RIM_KM + 10)).toBe(true);
  });

  it.each([
    ['Delhi', 77.2, 28.6],
    ['Riyadh', 46.7, 24.7],
    ['Kandy', 80.6, 7.3],
    ['Nairobi', 36.8, -1.3],
    ['Antananarivo', 47.5, -18.9],
    ['Alice Springs', 133.9, -23.7],
  ])('has %s on land', (_, longitude, latitude) => {
    expect(onLand(longitude, latitude)).toBe(true);
  });

  it.each([
    ['the anchor', 73.5, 0],
    ['the Arabian Sea', 65, 15],
    ['the Bay of Bengal', 88, 14],
    ['the Red Sea', 38, 20],
    ['the Persian Gulf', 51.5, 27],
    ['the Southern Ocean', 80, -45],
  ])('has %s at sea', (_, longitude, latitude) => {
    expect(onLand(longitude, latitude)).toBe(false);
  });

  it('has the great cities where they are', () => {
    const [x, y] = toMap(72.88, 19.07);
    const mumbai = geography.cities.find(({ at }) => Math.hypot(at[0] - x, at[1] - y) < 25);
    expect(mumbai?.people).toBeGreaterThan(5e6);
  });
});

describe('clouds placed by hand', () => {
  it.each([...CALM, ...GROWN])('fit into the volumes: $bearing at $away km', (cloud) => {
    const { away, radius, height } = cloud;
    // CUMULUS_REACH, and the way through that the tether needs.
    expect(away + 2 * radius).toBeLessThan(57);
    expect(away - 2 * radius).toBeGreaterThan(1);
    expect(height).toBeLessThan(13);
    expect(height).toBeGreaterThan(0.42 * radius);
  });
});

describe('sizes', () => {
  it('divide into tiles, and those into workgroups', () => {
    for (const { ground, weather, cumulus } of [SIZES, SMALL_SIZES]) {
      expect(weather % (WEATHER_TILES * 8)).toBe(0);
      expect(ground % 16).toBe(0);
      expect(cumulus % 32).toBe(0);
    }
  });

  it('match the letters of the climate', () => {
    const { width, height, texels } = climateImage();
    expect(texels.length).toBe(width * height * 4);
  });
});

describe('the shooting star of the film', () => {
  it('falls while the film looks at the night, past its middle', () => {
    const { days } = SHOTS.find(({ id }) => id === 'night') as (typeof SHOTS)[number];
    const [from, to] = days as [number, number];
    const t = (FILMED.days - from) / (to - from);
    expect(t).toBeGreaterThan(0.5);
    expect(t).toBeLessThan(0.7);
  });

  it('burns over the open sea, below the climber', () => {
    for (const at of [FILMED.begin, FILMED.end]) {
      expect(onLand(at[0], at[1])).toBe(false);
      const [x, y, z] = placeOf(at);
      expect(Math.hypot(x, y + EARTH_KM * 1e3, z) / 1e3 - EARTH_KM).toBeCloseTo(at[2] / 1e3, 3);
    }
  });
});

describe('the villages', () => {
  it('stand on the reefs of the map', () => {
    const lines = [...geography.reefs, ...geography.land];
    for (const [x, y] of VILLAGES) {
      const near = lines.some((line) =>
        line.some(([u, v], i) => {
          const [a, b] = line[Math.max(i - 1, 0)] as Position;
          return [0, 0.25, 0.5, 0.75].some(
            (t) => Math.hypot(u + (a - u) * t - x, v + (b - v) * t - y) < 2,
          );
        }),
      );
      // One lies in the middle of the lagoon.
      expect(near || (x === -33 && y === 61.8), `${x}, ${y}`).toBe(true);
    }
  });

  it('are below the horizon from the quay, and rise as the film leaves the anchor', () => {
    const nearest = Math.min(...VILLAGES.map(([x, y]) => Math.hypot(x, y)));
    expect(horizonOf(0.005)).toBeLessThan(nearest);
    expect(horizonOf(0.15)).toBeGreaterThan(Math.hypot(1, 42.9));
  });
});

describe('the file of the geography', () => {
  it('is refused where it is cut short', () => {
    const bytes = new Uint8Array(readFileSync(file));
    expect(() => unpack(bytes.subarray(0, 40000))).toThrow('cut short');
    expect(() => unpack(new Uint8Array())).toThrow('cut short');
  });
});
