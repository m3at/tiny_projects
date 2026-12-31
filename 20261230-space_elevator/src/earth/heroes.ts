import { DEPARTURE } from '../sim/climb.ts';

/**
 * The clouds that the first scenes of the film look at. Those of chance fill in around them, see fair_weather.wgsl.
 *
 * Until 05:33, when the climber departs, the sky is calm: a low bank along the horizon, and one great cloud far off to
 * the right of the tower. Then the morning's towers have grown, past which the climber rises.
 */
export type Hero = {
  /** Of the compass as seen from the tether, and how far away, in kilometres. */
  bearing: number;
  away: number;
  /** Of the body at its foot, and up to the crown, in kilometres. */
  radius: number;
  height: number;
};

export const CALM: Hero[] = [
  { bearing: 69, away: 29, radius: 3.6, height: 8.4 },
  { bearing: 78, away: 35, radius: 2.6, height: 4.2 },
  { bearing: 61, away: 36, radius: 2.4, height: 3.1 },
  { bearing: 49, away: 44, radius: 3.2, height: 2.1 },
  { bearing: 37, away: 41, radius: 3.6, height: 1.6 },
  { bearing: 25, away: 43, radius: 3, height: 2.3 },
  { bearing: 14, away: 38, radius: 2.8, height: 1.7 },
  { bearing: 1, away: 42, radius: 3.4, height: 2.6 },
];

export const GROWN: Hero[] = [
  // The one to rise past, and its lower neighbour.
  { bearing: 33, away: 5.2, radius: 1.2, height: 3.2 },
  { bearing: 43, away: 8.2, radius: 1.3, height: 2.1 },
  // Three behind it. The sun comes up to the right of them, at 90.
  { bearing: 58, away: 14, radius: 2.3, height: 5.4 },
  { bearing: 68, away: 19, radius: 2.5, height: 6.6 },
  { bearing: 76, away: 24, radius: 2.1, height: 4.4 },
  // Further off, for the first light.
  { bearing: 71, away: 46, radius: 4.2, height: 10.2 },
  { bearing: 101, away: 38, radius: 2.6, height: 3.8 },
  { bearing: 21, away: 33, radius: 2.8, height: 4.6 },
  { bearing: -8, away: 40, radius: 3, height: 3.2 },
  { bearing: 228, away: 7.5, radius: 1.3, height: 2.9 },
  { bearing: 205, away: 25, radius: 2.7, height: 5.8 },
  { bearing: 298, away: 27, radius: 2.4, height: 5.1 },
];

/**
 * Days since the midnight before departure at which the calm ends: some seconds before the climber leaves, so that the
 * scene which begins with that has the grown clouds from its first image on.
 */
export const CALM_UNTIL = DEPARTURE - 18 / 86400;

const number = (x: number) => x.toFixed(3);
/** East and north, then radius and height, all in metres. */
const row = ({ bearing, away, radius, height }: Hero) => {
  const b = (bearing * Math.PI) / 180;
  const metres = [Math.sin(b) * away, Math.cos(b) * away, radius, height].map((x) => x * 1000);
  return `vec4f(${metres.map(number).join(', ')})`;
};

export const HERO_CONSTANTS = `
const HEROES = array(${[...CALM, ...GROWN].map(row).join(', ')});
const CALM_COUNT = ${CALM.length};
const HERO_COUNT = ${CALM.length + GROWN.length};
`;
