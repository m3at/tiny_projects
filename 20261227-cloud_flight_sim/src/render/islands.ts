import type { Vec3 } from '../linear/vec3.ts';
import { clamp, ramp } from '../math.ts';
import { hash22 } from './hash.ts';

// Mirrors islands.wgsl and volcano.wgsl.
export const ISLAND_SPACING = 15000;

type IslandKind = 'atoll' | 'karst' | 'ridges' | 'volcano';
export type Island = {
  /** Grid cell, which identifies the island. */
  cell: [number, number];
  /** World position in metres. */
  x: number;
  z: number;
  /** Typical distance from there to the shore, in metres. */
  radius: number;
  kind: IslandKind;
  /** Compass direction (radians, 0 towards -z, clockwise) of the sheltered bay, or of the first lava flow. */
  harbour: number;
};

/** The one volcano that has its place: ahead of where the flight begins. */
const LANDMARK: Island = {
  cell: [-2, -2],
  x: -17600,
  z: -16400,
  radius: 3500,
  harbour: 2.2,
  kind: 'volcano',
};

/** Those that have been asked for, by cell. Every image asks for hundreds. */
const known = new Map<number, Island | undefined>();

export function islandIn(i: number, j: number) {
  const key = i * 1e6 + j;
  if (!known.has(key)) known.set(key, place(i, j));
  return known.get(key);
}

function place(i: number, j: number): Island | undefined {
  if (i === LANDMARK.cell[0] && j === LANDMARK.cell[1]) return LANDMARK;
  const h = hash22(i, j, 7);
  if (h[3] > 0.62) return undefined;
  const g = hash22(i, j, 8);
  let kind: IslandKind = g[0] < 0.34 ? 'atoll' : g[2] > 0.92 ? 'volcano' : 'ridges';
  let radius = kind === 'volcano' ? 2900 + 800 * h[2] : 1300 + 2300 * h[2] * h[2];
  // Too small for mountains.
  if (kind === 'ridges' && radius < 1350) {
    kind = 'karst';
    radius = 1500 + 450 * g[1];
  }
  return {
    cell: [i, j],
    x: (i + 0.5 + (h[0] - 0.5) * 0.62) * ISLAND_SPACING,
    z: (j + 0.5 + (h[1] - 0.5) * 0.62) * ISLAND_SPACING,
    radius,
    harbour: g[3] * 2 * Math.PI,
    kind,
  };
}

/** Altitude of the lava lake in the middle of a `volcano`, and of the rim around it, in metres. */
export function craterOf({ kind, radius }: Island) {
  if (kind !== 'volcano') return undefined;
  const rim = radius * 0.42;
  return { rim, lake: rim - 150 };
}

/** Openings through the rock of a `karst`: a gate at the edge of the field, and a tunnel through a ridge. */
export function archesOf({ kind, x, z, radius, harbour }: Island) {
  if (kind !== 'karst') return [];
  return [0, 1].map((i) => {
    const bearing = harbour + 2.6 * i;
    const out = radius * (1.25 - 0.78 * i);
    /** Middle of the way through, and its compass direction in radians. */
    return {
      x: x + Math.sin(bearing) * out,
      z: z - Math.cos(bearing) * out,
      heading: bearing + 0.9 + 0.3 * i,
    };
  });
}

/** Islands in the grid cells up to `reach` around a world position. */
export function islandsAround(x: number, z: number, reach: number): Island[] {
  const [i, j] = [Math.floor(x / ISLAND_SPACING), Math.floor(z / ISLAND_SPACING)];
  const found: Island[] = [];
  for (let a = i - reach; a <= i + reach; a++) {
    for (let b = j - reach; b <= j + reach; b++) {
      const island = islandIn(a, b);
      if (island) found.push(island);
    }
  }
  return found;
}

/** How much closer in metres an island has to be than the next one to count in full. */
const LEAD = 9000;

/**
 * The nearest of the islands that are `wanted`, and its presence from 0 to 1: none halfway to the next one, and
 * fading between two distances in metres.
 */
export function nearestIsland(
  [x, , z]: Readonly<Vec3>,
  wanted: (island: Island) => boolean,
  [near, far]: readonly [number, number],
) {
  const away = (island: Island) => Math.hypot(island.x - x, island.z - z);
  const [island, next] = islandsAround(x, z, 4)
    .filter(wanted)
    .sort((a, b) => away(a) - away(b));
  if (!island) return undefined;
  const distance = away(island);
  const alone = next ? clamp((away(next) - distance) / LEAD) : 1;
  return { island, presence: alone * ramp(far, near, distance) };
}
