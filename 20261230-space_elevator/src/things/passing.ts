import { addScaled, scale, type Vec3 } from '../linear/vec3.ts';
import { clamp, smoothstep } from '../math.ts';
import { weight } from '../sim/earth.ts';
import { CRADLE } from './places.ts';

/** How many satellites are near at most. */
export const PASSERS = 6;
/** Metres per second at which those in low orbits pass the ribbon, which moves along with the ground. */
const SPEED = 7100;
/** The same numbers from 0 to 1 for the same input. */
const chance = (n: number) => {
  const x = Math.sin(n * 127.1 + 11.7) * 43758.5453;
  return x - Math.floor(x);
};

/**
 * Satellites in low orbits around a camera at an altitude: places relative to it, and how much they glint. Each of a
 * few passes by, and another one some time later. Four numbers each.
 */
export function passers(time: number, altitude: number) {
  const out = new Float32Array(PASSERS * 4);
  // There are few below 300 km and above 2000 km.
  const many = clamp((altitude - 150e3) / 150e3, 0, 1) * clamp((2.6e6 - altitude) / 6e5, 0, 1);
  if (many === 0) return out;
  for (let i = 0; i < PASSERS; i++) {
    const period = 17 + 7 * i;
    const turn = Math.floor(time / period + chance(i));
    const t = ((time / period + chance(i)) % 1) - 0.5;
    const id = turn * 13 + i * 101;
    // Eastwards or towards a pole, as orbits are inclined.
    const incline = (chance(id + 1) * 1.9 - 0.95) * (Math.PI / 2);
    const along: Vec3 = [Math.cos(incline), 0, Math.sin(incline)];
    const aside: Vec3 = [-along[2], 0, along[0]];
    const miss = (chance(id + 2) < 0.5 ? -1 : 1) * (18e3 + 210e3 * chance(id + 3) ** 2);
    const above = -160e3 + 230e3 * chance(id + 4);
    const seconds = t * period;
    const p = addScaled(addScaled([0, above, 0], aside, miss), along, SPEED * seconds);
    // The first are only 60 km away when they come and go.
    const shown = many * smoothstep(0.5, 0.38, Math.abs(t));
    // A flat side mirrors the sun for a moment.
    const flash = Math.exp(-(((seconds - (chance(id + 5) * 6 - 3)) / 0.5) ** 2));
    out.set(
      [...p, shown * (0.25 + 9 * chance(id + 6) * flash) * Math.min(6e4 / Math.hypot(...p), 1.5)],
      i * 4,
    );
  }
  return out;
}

/** Height of the hinges of a ship's petals above its middle, and their size compared to those of a climber. */
export const CRADLE_SHIP = { hinges: 5.4, scale: 0.36 };
/** Seconds from one ship to the next, and how long it takes to bring one out on the arm and to let it go. */
const [EVERY, OUT, HELD] = [260, 22, 50];

/** The ship at the cradle: its place relative to that, and how far its petals are open. */
export function shipAt(time: number): { at: Vec3; open: number } {
  const t = (time + 190) % EVERY;
  const reach = clamp(t / OUT, 0, 1);
  const at: Vec3 = [15 + 19 * reach * reach * (3 - 2 * reach), 0, 0];
  const free = Math.max(t - HELD, 0);
  // Springs push it off, and then it falls, as everything here still does when let go.
  const moved = addScaled(
    scale([1, 0, 0.12], 0.5 * free),
    [0, -1, 0],
    (weight(CRADLE) * free * free) / 2,
  );
  return { at: addScaled(at, moved, 1), open: clamp((free - 5) / 38, 0, 1) };
}
