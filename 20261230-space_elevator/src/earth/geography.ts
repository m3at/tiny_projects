/**
 * Coasts, ranges, deserts, rivers and cities, packed by tools/geography/pack.ts from Natural Earth (public domain).
 *
 * All positions are in kilometres on an azimuthal equidistant map around the anchor, x east and y north. They are
 * quantised after bending that plane by asinh, so that steps are 50 m wide at the anchor and 4 km at the limb.
 * Only the hemisphere is stored that shows from the tether.
 */

import { EARTH_RADIUS } from '../sim/earth.ts';
import { SITE_LONGITUDE } from '../sim/sky.ts';

export type Position = [x: number, y: number];
export type Region = {
  kind: number;
  /** Metres above the sea of its floor, and of its summits. */
  base: number;
  peak: number;
  outline: Position[];
};
export type Geography = {
  land: Position[][];
  lakes: Position[][];
  reefs: Position[][];
  rivers: Position[][];
  regions: Region[];
  /** Metres above the sea. */
  peaks: { at: Position; height: number }[];
  /** Inhabitants. */
  cities: { at: Position; people: number }[];
};

/** What lies in a region, apart from its height. */
export const KINDS = ['height', 'sand', 'rock', 'fields', 'marsh', 'red', 'salt'] as const;

export const ANCHOR_LONGITUDE = SITE_LONGITUDE;
export const EARTH_KM = EARTH_RADIUS / 1e3;
/** Positions stop here, a bit more than a quarter of the way around the planet. */
export const RIM_KM = 10600;
const BEND_KM = 100;
/** Steps of the bent plane. */
export const STEPS = 2048;

/** From degrees to the map. */
export function toMap(longitude: number, latitude: number): Position {
  const [l, p] = [((longitude - ANCHOR_LONGITUDE) * Math.PI) / 180, (latitude * Math.PI) / 180];
  const [x, y, z] = [Math.cos(p) * Math.sin(l), Math.sin(p), Math.cos(p) * Math.cos(l)];
  const across = Math.hypot(x, y);
  const r = Math.min(Math.atan2(across, z) * EARTH_KM, RIM_KM);
  return across < 1e-12 ? [0, 0] : [(x / across) * r, (y / across) * r];
}

export function bend([x, y]: Position): Position {
  const r = Math.hypot(x, y);
  const k = r === 0 ? 0 : (Math.asinh(r / BEND_KM) / r) * STEPS;
  return [x * k, y * k];
}

export function unbend([x, y]: Position): Position {
  const w = Math.hypot(x, y) / STEPS;
  const k = w === 0 ? 0 : (Math.sinh(w) * BEND_KM) / (w * STEPS);
  return [x * k, y * k];
}

/** Whole numbers, seven bits to a byte, the last of which has its high bit clear. */
export function unpack(bytes: Uint8Array): Geography {
  let at = 0;
  const count = () => {
    let [value, scale] = [0, 1];
    for (;;) {
      const byte = bytes[at++];
      // Without an end, a file that is cut short would be read forever.
      if (byte === undefined) throw new Error('the geography is cut short');
      value += (byte & 127) * scale;
      if (byte < 128) return value;
      scale *= 128;
    }
  };
  const signed = () => {
    const n = count();
    return n % 2 ? -(n + 1) / 2 : n / 2;
  };
  const list = <T>(read: () => T) => Array.from({ length: count() }, read);

  const cursor: Position = [0, 0];
  const position = (): Position => {
    cursor[0] += signed();
    cursor[1] += signed();
    return unbend(cursor);
  };
  const line = () => list(position);

  const [land, lakes, reefs, rivers] = [list(line), list(line), list(line), list(line)];
  const regions = list(() => ({
    kind: count(),
    base: count() * 50,
    peak: count() * 50,
    outline: line(),
  }));
  const peaks = list(() => ({ at: position(), height: count() * 50 }));
  const cities = list(() => ({ at: position(), people: 1000 * 2 ** (count() / 4) }));
  return { land, lakes, reefs, rivers, regions, peaks, cities };
}
