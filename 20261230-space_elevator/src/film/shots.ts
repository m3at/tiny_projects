import type { Vec3 } from '../linear/vec3.ts';
import { lerp, smoothstep } from '../math.ts';
import type { Look } from '../renderer.ts';
import { dayAt } from '../sim/climb.ts';
import { GEO_ALTITUDE, seaLevel } from '../sim/earth.ts';
import type { View } from '../world.ts';
import { beside, ease, horizonDip, lookAlong, lookAt, towards, zoom } from './lens.ts';

/** What a shot knows: how far it is, 0 to 1, and the state of the journey at that moment. */
export type Moment = { t: number; seconds: number; days: number; climber: number };

export type Shot = {
  /** Shown on the line of altitudes, and in the address. */
  id: string;
  /** Of the film. */
  seconds: number;
  /** Days of the journey at the beginning and at the end, or how to get there. */
  days: readonly [from: number, to: number] | ((t: number) => number);
  view: (moment: Moment) => View;
  /** Inside the cabin, behind its glass. */
  inside?: boolean;
  /** Words, and the second at which they appear. */
  words?: readonly { at: number; text: string; lasts?: number; title?: boolean }[];
  /** Seconds of dissolving from the shot before. */
  dissolve?: number;
  /** Stops of exposure above what the meter says. */
  bias?: number | ((t: number) => number);
  /** Or the exposure itself, as a power of two. */
  stops?: (t: number) => number;
  lamps?: number;
  look?: Partial<Look>;
  /** Hours that the petals take to open or fold, where time runs so fast that minutes do not show. */
  petalHours?: number;
};

/** The time of day on a day of the journey, which begins with 0. */
const at = (day: number, hour: number, minute = 0) => day + (hour + minute / 60) / 24;
/** Where the eyes of someone standing at the window are, in a direction from the ribbon. */
const window = (climber: number, bearing: number, away = 4.3, height = 1.5) =>
  beside(climber, bearing, away, height);

const ARRIVAL_EYE: Vec3 = [14.5, GEO_ALTITUDE - 47, 9.5];
/** Altitude of the climber as it arrives, so that the camera turns evenly from the Earth up to the hub. */
function arriving(t: number) {
  const angle = -88.7 + 158.5 * (1 - (1 - t ** 2.9) ** 1.6);
  const away = Math.hypot(ARRIVAL_EYE[0], ARRIVAL_EYE[2]);
  return Math.min(ARRIVAL_EYE[1] + away * Math.tan((angle * Math.PI) / 180), GEO_ALTITUDE);
}

export const SHOTS: readonly Shot[] = [
  {
    id: 'thread',
    seconds: 46,
    // From a boat, 150 km away: right below it, the lit part of the ribbon would be overhead.
    days: [at(0, 4, 56), at(0, 5, 27)],
    view: ({ t }) =>
      lookAlong(beside(0, 205, 150e3, seaLevel(150e3) + 3), towards(25, ease(48, 35, t * 2.4)), 74),
    words: [
      { at: 8, text: 'The Thread', title: true, lasts: 7 },
      { at: 26, text: 'The sun finds the ribbon long before it finds the sea.', lasts: 9 },
    ],
  },
  {
    id: 'anchor',
    seconds: 24,
    days: [at(0, 5, 27), at(0, 5, 31)],
    view: ({ t }) => lookAt(beside(0, 226 - 5 * t, 185, 5.3 + 0.3 * t), [0, 30 + 5 * t, 0], 58),
    words: [{ at: 5, text: 'Equatorial Channel, Maldives. 0° N, 73.5° E' }],
    bias: 0.3,
    dissolve: 3.5,
  },
  {
    id: 'leaving',
    seconds: 22,
    days: (t) => dayAt(14 + ease(0, 1, Math.max(t * 1.1 - 0.1, 0)) * 330),
    view: ({ t, climber }) =>
      lookAt(beside(0, 214 - 22 * t, 520 - 60 * t, 120 + 60 * t), [0, 34 + 0.55 * climber, 0], 46),
    bias: 0.4,
    dissolve: 3,
  },
  {
    id: 'departure',
    seconds: 34,
    days: (t) => dayAt(lerp(370, 1500, t)),
    view: ({ t, climber }) =>
      lookAlong(window(climber, 70), towards(ease(56, 84, t), ease(-9, -4, t)), 62),
    inside: true,
    bias: 0.4,
    dissolve: 2.5,
  },
  {
    id: 'clouds',
    seconds: 31,
    days: (t) => dayAt(lerp(1500, 7400, t)),
    view: ({ t, climber }) =>
      lookAt(beside(climber, 250 - 26 * t, 46, 10 - 14 * t), [0, climber + 4, 0], 50),
    bias: 0.8,
    dissolve: 2.5,
  },
  {
    id: 'sunrise',
    seconds: 36,
    days: (t) => dayAt(lerp(20500, 28500, t)),
    view: ({ t, climber }) =>
      lookAlong(window(climber, 84), towards(ease(74, 90, t), ease(-1.5, -4.5, t)), 58),
    inside: true,
    lamps: 0.6,
    bias: 0.2,
    dissolve: 2.5,
  },
  {
    id: 'petals',
    seconds: 36,
    days: (t) => dayAt(zoom(39000, 90000, t)),
    view: ({ t, climber }) =>
      lookAt(
        beside(climber, 238 - 30 * t, ease(70, 170, t), ease(8, 48, t)),
        [0, climber + 6, 0],
        48,
      ),
    words: [{ at: 5, text: 'Above the air there is only sunlight to climb by.' }],
    dissolve: 2.5,
  },
  {
    id: 'morning',
    seconds: 40,
    days: (t) => dayAt(zoom(95e3, 640e3, t)),
    view: ({ t, climber }) =>
      lookAlong(beside(climber, 180, 3, -16), towards(ease(-4, 0, t), ease(-52, -78, t)), 56),
    bias: -1,
    dissolve: 3,
  },
  {
    id: 'dusk',
    seconds: 38,
    days: [at(0, 18, 10), at(0, 20, 50)],
    view: ({ t, climber }) => {
      const pitch = -horizonDip(climber);
      return lookAt(
        beside(climber, 95 - 20 * t, 150, 82),
        [0, climber - 150 * Math.tan((-pitch * Math.PI) / 180) * 0.12, 0],
        46,
      );
    },
    petalHours: 0.32,
    dissolve: 3,
  },
  {
    id: 'night',
    seconds: 52,
    days: [at(0, 21, 30), at(0, 23, 50)],
    // A child kneels at the glass on the left. Halfway, a shooting star falls below them both.
    view: ({ t, climber }) =>
      lookAlong(
        [5.438, climber + 1.58, -1.457],
        towards(ease(20, 22, t), ease(-44.5, -43.5, t)),
        58,
      ),
    inside: true,
    lamps: 0.05,
    words: [{ at: 8, text: 'Without the sun, we wait.' }],
    bias: 0.9,
    dissolve: 3,
  },
  {
    id: 'second-sunrise',
    seconds: 22,
    days: [at(1, 3, 36), at(1, 3, 53)],
    // The sun comes up right behind the flower.
    view: ({ t, climber }) =>
      lookAt(beside(climber, 272, 128 - 14 * t, 98 - 12 * t), [0, climber + 2, 0], 44),
    petalHours: 0.32,
    dissolve: 3,
  },
  {
    id: 'desk',
    seconds: 17,
    days: [1.276, 1.333],
    // The shadow of a paper crane passes over a child's drawing.
    view: ({ t, climber }) =>
      lookAt(
        [lerp(4.83, 4.85, t), climber + lerp(1.52, 1.47, t), lerp(-0.55, -0.58, t)],
        [5.26, climber + lerp(0.955, 0.95, t), -0.585],
        50,
      ),
    inside: true,
    lamps: 0.8,
    stops: () => 0.1,
    dissolve: 3,
  },
  {
    id: 'mars',
    seconds: 30,
    days: [dayAt(3.75e6), dayAt(3.98e6)],
    // The pendulum hangs before the Earth.
    view: ({ t, climber }) =>
      lookAlong([4.98, climber + 1.66, 0.44], towards(ease(111, 115, t), ease(-42, -44, t)), 44),
    inside: true,
    lamps: 4,
    stops: () => 1,
    words: [{ at: 7, text: 'Here you would weigh what you weigh on Mars.' }],
    dissolve: 3,
  },
  {
    id: 'globe',
    seconds: 34,
    days: [dayAt(7.9e6), dayAt(9.3e6)],
    view: ({ t, climber }) =>
      lookAt(beside(climber, 150 + 30 * t, 175, 262), [0, climber - ease(250, 215, t), 0], 56),
    bias: -0.8,
    words: [{ at: 21, text: 'And here, on the moon.' }],
    dissolve: 3,
  },
  {
    id: 'days',
    seconds: 38,
    days: [dayAt(11.5e6), dayAt(33e6)],
    // From above, the flower lies on the Earth, which shrinks until both are of one size.
    view: ({ t, climber }) =>
      lookAlong(
        beside(climber, 200, 26, ease(330, 390, t)),
        towards(20, -86.5),
        ease(47, 36, t),
        towards(20 + 24 * t),
      ),
    petalHours: 1.1,
    bias: -0.3,
    dissolve: 3,
  },
  {
    id: 'station',
    seconds: 34,
    days: (t) => lerp(7.35, 7.375, t),
    // Up from below the ring and over it, until the Earth lies underneath.
    view: ({ t }) => {
      const up = (ease(-14, 74, t) * Math.PI) / 180;
      const away = ease(330, 430, t);
      const eye = beside(GEO_ALTITUDE, ease(168, 126, t), away * Math.cos(up), away * Math.sin(up));
      return lookAt(eye, [0, GEO_ALTITUDE + ease(36, -85, t), 0], ease(54, 50, t));
    },
    stops: () => -0.2,
    dissolve: 3,
  },
  {
    id: 'ring',
    seconds: 19,
    days: (t) => lerp(7.42, 7.43, t),
    view: ({ t }) =>
      lookAt(
        [68 - 10 * t, GEO_ALTITUDE + 62 - 20 * t, 58 - 16 * t],
        [99 - 6 * t, GEO_ALTITUDE + 20, 15 + 12 * t],
        45,
      ),
    stops: () => -0.3,
    dissolve: 3,
  },
  {
    id: 'weightless',
    seconds: 30,
    // Almost there. The child's drawing drifts over the window in the floor, and its flower over the Earth.
    days: (t) => lerp(7.5, 7.53, t),
    view: ({ t, climber }) =>
      lookAlong([4.3, climber + 1.6, 0], towards(0, -89.99), ease(41, 38, t), [0, 0, -1]),
    inside: true,
    lamps: 0.6,
    stops: () => 0.1,
    words: [{ at: 8, text: 'Thirty-five thousand kilometres. Nothing falls.' }],
    dissolve: 3,
  },
  {
    id: 'arrival',
    seconds: 23,
    days: (t) => dayAt(arriving(t)),
    // Floating in the cage of the hub, while the climber comes up from the Earth and docks above.
    view: ({ t }) => {
      const height = arriving(t);
      const near = smoothstep(-160, -30, height - GEO_ALTITUDE);
      return lookAt(ARRIVAL_EYE, [0, height + 14 - 11 * near, 0], 40 + 16 * near);
    },
    lamps: 2,
    stops: () => -0.4,
    dissolve: 3,
  },
  {
    id: 'eclipse',
    seconds: 78,
    // The sun reaches the edge at 23:32, and is right behind the middle at 00:07.
    days: (t) => lerp(at(7, 23, 17), at(8, 0, 7), smoothstep(0, 0.86, t)),
    view: ({ t }) =>
      // Edge-on, so that the ribbon does not cut the ring.
      lookAlong([0, 35785960, 1.3], towards(0, -89.99), ease(46, 31, t), [0, 0, -1]),
    words: [{ at: 54, text: 'All the sunrises, and all the sunsets.', lasts: 11 }],
    // As eyes do: blinded first, and then the dark fills with lights.
    lamps: 0.3,
    stops: (t) => lerp(0.5, 16.9, smoothstep(0.2, 0.7, t)),
    dissolve: 3,
  },
  {
    id: 'outward',
    seconds: 46,
    // The edge of the Earth's shadow comes down the ribbon, as in the first scene.
    days: (t) =>
      lerp(at(8, 0, 12), at(8, 0, 36.2), smoothstep(0.2, 0.75, t)) +
      Math.max(t - 0.7, 0) * at(0, 0, 3.2),
    // Outwards, and to the east, as from the south the ribbon shows only its edge. At last we look up: farther out, it is
    // in the sun again.
    view: ({ t }) => {
      const out = ease(0, 1, Math.min(t * 1.3, 1));
      const eye = beside(GEO_ALTITUDE, 125, zoom(45, 1.1e6, out), zoom(420, 5e6, out));
      const [x, , z] = towards(ease(0, -55, t * 1.7));
      const turn = (ease(0, 128, Math.max((t - 0.5) / 0.42, 0)) * Math.PI) / 180;
      const [sin, cos] = [Math.sin(turn), Math.cos(turn)];
      return lookAlong(eye, [x * sin, -cos, z * sin], ease(40, 62, t), [x * cos, sin, z * cos]);
    },
    lamps: 1,
    stops: (t) => lerp(16.9, 17.9, smoothstep(0.55, 0.85, t)),
    words: [{ at: 35, text: 'The ribbon goes on.', lasts: 10 }],
    dissolve: 4,
  },
];

export const LENGTH = SHOTS.reduce((sum, { seconds }) => sum + seconds, 0);
