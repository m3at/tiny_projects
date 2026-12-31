/** Fishermen who go out before dawn, and what the sea shows of their boats. */

import type { Vec3 } from '../linear/vec3.ts';
import { DEPARTURE } from '../sim/climb.ts';
import { seaLevel } from '../sim/earth.ts';

const RAD = Math.PI / 180;

/** All go in wide circles, which are straight lines to the eye and never lead anyone away for good. */
type Boat = {
  /** Where it is when the climber leaves: degrees from north, and metres from the ribbon. */
  from: readonly [bearing: number, away: number];
  /** Where it is heading then, in degrees. */
  course: number;
  /** Metres, to the right of its course, or to the left if below 0. */
  radius: number;
  /** Metres per second. */
  speed: number;
  /** Of its lamp, which attracts fish: how many times brighter it is than eight lanterns of the port. */
  lamp: number;
};

const boat = (
  bearing: number,
  away: number,
  course: number,
  speed: number,
  lamp: number,
  radius: number,
): Boat => ({ from: [bearing, away], course, speed, lamp, radius });

export const FLEET: readonly Boat[] = [
  // On their way out, close to the port. Seen from the south-west, the first
  // crosses the light of the dawn, and the second passes before the ring.
  boat(97, 338, 2, 4.6, 3.2, 1500),
  boat(174, 279, 287, 3.8, 3, -1900),
  boat(24, 870, 52, 5.2, 3, 2600),
  boat(61, 1480, 71, 4.4, 2.4, -3200),
  boat(352, 1950, 21, 5.6, 3.4, 4100),
  boat(236, 1240, 205, 4.8, 2.8, 2300),
  // At the fishing grounds, where they hardly move.
  boat(45, 4050, 120, 1.1, 3.6, 260),
  boat(49.5, 4420, 15, 0.8, 2.2, -190),
  boat(43.2, 4780, 250, 1.4, 3, 340),
  boat(75, 7350, 80, 1.2, 4, 300),
  boat(79.5, 7050, 200, 0.7, 2.4, 210),
  boat(77.4, 8200, 310, 1.5, 3.3, -420),
  boat(83, 7900, 40, 2.1, 2.7, 700),
  boat(29, 11600, 170, 1, 3.8, 320),
  boat(32.6, 12300, 60, 1.3, 2.9, -280),
  boat(61, 16400, 10, 1.2, 4.2, 350),
  boat(63.4, 17300, 140, 0.9, 3.1, 260),
  boat(58.8, 17900, 270, 1.6, 3.6, -500),
  boat(73.5, 17800, 30, 1.1, 5, 300),
  boat(76.2, 19600, 180, 1.4, 4, 400),
  boat(35, 19400, 95, 1.2, 4.6, 300),
  boat(36.8, 20900, 330, 1, 3.6, -260),
  // Home to the atolls, with the catch of the night.
  boat(12, 5600, 338, 5.8, 2.8, 60e3),
  boat(37, 8300, 331, 5.4, 3, 60e3),
  boat(203, 3100, 190, 6, 2.6, 60e3),
];
/** Metres of the lamp above the sea, on its mast. */
const LAMP = 4.6;

export type Sailing = { at: Vec3; bearing: number };

/** Where they all are, in the site frame, some seconds after the midnight before the climber leaves. */
export function sailing(seconds: number): Sailing[] {
  const since = seconds - DEPARTURE * 86400;
  return FLEET.map(({ from: [bearing, away], course, radius, speed }) => {
    const now = course * RAD + (speed * since) / radius;
    const [x, z] = [away * Math.sin(bearing * RAD), -away * Math.cos(bearing * RAD)];
    const [east, south] = [
      x + radius * (Math.cos(course * RAD) - Math.cos(now)),
      z + radius * (Math.sin(course * RAD) - Math.sin(now)),
    ];
    return { at: [east, seaLevel(Math.hypot(east, south)), south], bearing: now };
  });
}

/** Their lamps, as `lampList` in sea.wgsl has them after those of the port. */
export const fleetLamps = (boats: readonly Sailing[], tint: readonly number[]) =>
  new Float32Array(
    boats.flatMap(({ at: [x, y, z] }, i) => [
      x,
      y + LAMP,
      z,
      4 * (FLEET[i]?.lamp ?? 0),
      ...tint,
      0,
    ]),
  );

/** Their courses, for `boatList`: a direction to the east and south, one over the radius of the turn, and the speed. */
export const fleetCourses = (boats: readonly Sailing[]) =>
  new Float32Array(
    boats.flatMap(({ bearing }, i) => {
      const { radius = 1, speed = 0 } = FLEET[i] ?? {};
      return [Math.sin(bearing), -Math.cos(bearing), 1 / radius, speed];
    }),
  );
