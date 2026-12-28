import type { Surface } from './aerodynamics.ts';
import { boat, type Hull } from './hull.ts';

/** What sets one aircraft apart from another. SI units. */
export type Airframe = {
  /** With empty tanks. */
  mass: number;
  /** Moments of inertia about the pitch, yaw and roll axes. */
  inertia: [pitch: number, yaw: number, roll: number];
  wing: Wing;
  /** Every piece that meets the air, those of the wing first. */
  surfaces: Surface[];
  /** Drag coefficient of the surfaces' skin. */
  dragSkin: number;
  /** Areas that would have the same drag: of the body, of idling engines, of the airbrake, and near Mach 1. */
  dragArea: { body: number; idle: number; brake: number; wave: number };
  /** Thrust in newtons at sea level for engine power in [0, 1] and speed. */
  thrust: (power: number, speed: number) => number;
  /** How fast the engine follows the throttle, per second. */
  spool: number;
  /** Height at which the thrust acts. */
  thrustLine: number;
  /** Area of all propeller discs, 0 without any. */
  disc: number;
  /** Torque per newton of thrust from fully turned nozzles, in metres. */
  vectoring: number;
  /** Thrust in newtons at sea level that the afterburner adds, 0 without one. */
  afterburner: number;
  /** Sharpness with which the control laws answer: 1 for a light aircraft, less for a heavy one. */
  response: number;
  /** Computers fly it even without assist, as they do in modern fighters. */
  flyByWire: boolean;
  /** What the control laws allow: load factors in g, angle of attack, sideslip and roll in rad/s. */
  limits: { push: number; pull: number; alpha: number; slip: number; roll: number };
  /** Power that the engine starts at, and the speed it gives. */
  cruise: { power: number; speed: number };
  /** Kilograms of water that the tanks hold, 0 without any. */
  tank: number;
  /** What it floats on, if it can. */
  hull?: Hull;
};

export type Wing = {
  area: number;
  span: number;
  /** Lateral position of the root, height and distance behind the centre of gravity. */
  root: number;
  height: number;
  back: number;
  /** Chord at the tip as a share of that at the root. */
  taper: number;
  /** How far back the tip lies. */
  sweep: number;
  dihedral: number;
  incidence: number;
  /** Reduction of the angle at the tips, which keeps them flying when the root stalls. */
  washout: number;
  stall: number;
  /** What the flaps add to the angle of attack in slow flight. */
  flaps?: number;
  /** Change in angle of attack at full aileron, and the share of the half span where it starts. */
  aileron: { effect: number; start: number };
  inSlipstream?: number;
};

export const aspectRatio = ({ area, span }: Wing) => (span * span) / area;

/** Strips on each side of a wing. */
const STRIPS = 4;

export function strips(shape: Wing): Surface[] {
  const { area, span, root, taper, aileron, dihedral } = shape;
  const half = span / 2;
  const cuts = Array.from({ length: STRIPS }, (_, i) => {
    const share = (i + 0.5) / STRIPS;
    const x = root + share * (half - root);
    // Air slips around the tips, so lift fades towards them like an ellipse.
    return { share, x, load: (1 - (1 - taper) * share) * Math.sqrt(1 - (x / half) ** 2) };
  });
  const total = cuts.reduce((sum, { load }) => sum + load, 0);
  return [-1, 1].flatMap((side) =>
    cuts.map(({ share, x, load }, i): Surface => {
      // Strips that are only partly in front of an aileron get part of its effect.
      const covered = Math.min(Math.max((i + 1) / STRIPS - aileron.start, 0) * STRIPS, 1);
      return {
        at: [side * x, shape.height + x * Math.tan(dihedral), shape.back + share * shape.sweep],
        normal: [-side * Math.sin(dihedral), Math.cos(dihedral), 0],
        area: (area / 2) * (load / total),
        chord: area / span,
        aspect: aspectRatio(shape),
        incidence: shape.incidence - shape.washout * share,
        stall: shape.stall,
        inSlipstream: i === 0 ? shape.inSlipstream : 0,
        ...(covered > 0 && {
          control: { axis: 'roll', effect: -side * aileron.effect * covered },
        }),
      };
    }),
  );
}

type Tail = Pick<Surface, 'at' | 'area' | 'chord' | 'aspect' | 'stall' | 'inSlipstream'> & {
  /** Change in angle of attack at full deflection. */
  effect: number;
};

const mirrored = ([x, y, z]: Surface['at']): Surface['at'] => [-x, y, z];

/** Both halves of a horizontal tail, given the right one. */
export const tailplane = ({ effect, ...half }: Tail): Surface[] =>
  [half.at, mirrored(half.at)].map((at) => ({
    ...half,
    at,
    normal: [0, 1, 0],
    incidence: 0,
    control: { axis: 'pitch', effect: -effect },
    behindWing: true,
  }));

export const fin = ({ effect, ...shape }: Tail): Surface => ({
  ...shape,
  normal: [1, 0, 0],
  incidence: 0,
  control: { axis: 'yaw', effect: -effect },
});

/** The side of the fuselage, which lets the aircraft fly on its edge. */
export const flank = (area: number, back: number): Surface => ({
  at: [0, 0, back],
  normal: [1, 0, 0],
  area,
  chord: 3,
  aspect: 0.5,
  incidence: 0,
  stall: 0.6,
});

/** Power in watts turned into thrust, up to what the propeller can pull standing still. */
export const propellerThrust =
  (watts: number, standing: number) => (power: number, speed: number) =>
    power * Math.min(standing * (1 - speed / 600), (0.82 * watts) / Math.max(speed, 1));

const propellerWing: Wing = {
  area: 14.5,
  span: 10.2,
  root: 0.5,
  height: -0.3,
  back: -0.08,
  taper: 0.55,
  sweep: 0.1,
  dihedral: 0.06,
  incidence: 0.015,
  washout: 0.01,
  stall: 0.34,
  aileron: { effect: 0.105, start: 0.4 },
  inSlipstream: 0.4,
};

/**
 * A light aerobatic aircraft with far more power than it needs: quick in roll, and able to hang on
 * its propeller, whose slipstream keeps the tail working at any speed.
 */
const propeller: Airframe = {
  mass: 1300,
  inertia: [2700, 4000, 1700],
  wing: propellerWing,
  surfaces: [
    ...strips(propellerWing),
    ...tailplane({
      at: [0.9, 0.3, 4.3],
      area: 1.7,
      chord: 1,
      aspect: 4,
      stall: 0.45,
      effect: 0.3,
      inSlipstream: 0.7,
    }),
    fin({
      at: [0, 0.95, 4.5],
      area: 2,
      chord: 1.2,
      aspect: 2.2,
      stall: 0.5,
      effect: 0.4,
      inSlipstream: 0.7,
    }),
    flank(12, -0.4),
  ],
  dragSkin: 0.007,
  dragArea: { body: 0.12, idle: 1, brake: 2, wave: 0 },
  thrust: propellerThrust(1_900_000, 21_000),
  spool: 2.5,
  thrustLine: 0,
  disc: 3.9,
  vectoring: 0,
  afterburner: 0,
  response: 1,
  flyByWire: false,
  limits: { push: -8, pull: 14, alpha: 0.285, slip: 0.4, roll: 3.14 },
  cruise: { power: 0.5, speed: 155 },
  tank: 0,
};

const jetWing: Wing = {
  area: 38,
  span: 10.2,
  root: 0.8,
  height: 0,
  back: -0.35,
  taper: 0.35,
  sweep: 2,
  dihedral: -0.03,
  incidence: 0.01,
  washout: 0,
  stall: 0.6,
  aileron: { effect: 0.2, start: 0.35 },
};

/** A supersonic fighter, tuned for the joy of it rather than after a real one. */
const jet: Airframe = {
  mass: 6500,
  inertia: [42_000, 48_000, 9000],
  wing: jetWing,
  surfaces: [
    ...strips(jetWing),
    ...tailplane({ at: [2, 0, 5.2], area: 4.6, chord: 2, aspect: 3, stall: 0.7, effect: 0.42 }),
    ...[-1, 1].map((side) =>
      fin({
        at: [side * 1.5, 1.4, 4.2],
        area: 4.4,
        chord: 2.2,
        aspect: 2,
        stall: 0.7,
        effect: 0.3,
      }),
    ),
    flank(28, -1),
  ],
  dragSkin: 0.006,
  dragArea: { body: 0.3, idle: 2.6, brake: 4.5, wave: 0.95 },
  thrust: (power) => 95_000 * power ** 1.5,
  afterburner: 285_000,
  spool: 2.5,
  thrustLine: 0,
  disc: 0,
  vectoring: 2.2,
  response: 1,
  flyByWire: true,
  limits: { push: -18, pull: 27, alpha: 0.52, slip: 0.3, roll: 3.5 },
  cruise: { power: 0.55, speed: 280 },
  tank: 0,
};

const seaplaneWing: Wing = {
  area: 21,
  span: 10.6,
  root: 0.6,
  height: 0.3,
  back: -0.05,
  taper: 0.7,
  sweep: 0,
  dihedral: 0.05,
  incidence: 0.02,
  washout: 0.02,
  stall: 0.55,
  flaps: 0.1,
  aileron: { effect: 0.14, start: 0.4 },
};

/** A light amphibian with a large wing and an electric motor: it turns on the spot and hardly ever stalls. */
const seaplane: Airframe = {
  mass: 700,
  inertia: [1400, 2100, 900],
  wing: seaplaneWing,
  surfaces: [
    ...strips(seaplaneWing),
    ...tailplane({
      at: [0.85, 0.86, 3.35],
      area: 1.7,
      chord: 0.95,
      aspect: 4,
      stall: 0.6,
      effect: 0.5,
      inSlipstream: 0.3,
    }),
    fin({
      at: [0, 0.45, 3.4],
      area: 1.5,
      chord: 1,
      aspect: 2,
      stall: 0.5,
      effect: 0.4,
      inSlipstream: 0.6,
    }),
    flank(6, -0.4),
  ],
  dragSkin: 0.007,
  dragArea: { body: 0.2, idle: 1.4, brake: 2, wave: 0 },
  thrust: propellerThrust(330_000, 5600),
  spool: 9,
  thrustLine: 0.4,
  disc: 2.4,
  vectoring: 0,
  afterburner: 0,
  response: 1,
  flyByWire: false,
  limits: { push: -4, pull: 8, alpha: 0.35, slip: 0.4, roll: 2.6 },
  cruise: { power: 0.4, speed: 75 },
  tank: 0,
  hull: boat({
    keel: -1,
    waterline: -0.62,
    bow: -2.9,
    step: 0.25,
    stern: 2.6,
    beam: 1.25,
    floats: [
      { at: [1, -0.74, -0.3], area: 0.8 },
      // The tips of the wings.
      { at: [5, 0.45, 0], area: 0.5 },
    ],
    landing: 40,
  }),
};

const scooperWing: Wing = {
  area: 100,
  span: 28.6,
  root: 1.3,
  height: 1.38,
  back: -0.24,
  taper: 0.9,
  sweep: 0,
  dihedral: 0.08,
  incidence: 0.03,
  washout: 0.02,
  stall: 0.46,
  flaps: 0.13,
  aileron: { effect: 0.3, start: 0.5 },
  inSlipstream: 0.5,
};

/** A flying boat with two turboprops that weighs half as much again with full tanks. */
const scooper: Airframe = {
  mass: 12_900,
  inertia: [260_000, 430_000, 200_000],
  wing: scooperWing,
  surfaces: [
    ...strips(scooperWing),
    ...tailplane({
      at: [2.8, 3.4, 9.6],
      area: 14,
      chord: 2.3,
      aspect: 4.5,
      stall: 0.45,
      effect: 0.42,
      inSlipstream: 0.4,
    }),
    fin({
      at: [0, 3.8, 9.8],
      area: 24,
      chord: 3,
      aspect: 2,
      stall: 0.5,
      effect: 0.35,
      inSlipstream: 0.4,
    }),
    flank(45, -0.8),
  ],
  dragSkin: 0.008,
  dragArea: { body: 2.4, idle: 12, brake: 22, wave: 0 },
  thrust: propellerThrust(4_800_000, 90_000),
  spool: 1.6,
  thrustLine: 1.5,
  disc: 24.6,
  vectoring: 0,
  afterburner: 0,
  response: 0.45,
  flyByWire: false,
  limits: { push: -1, pull: 3.4, alpha: 0.34, slip: 0.2, roll: 0.75 },
  cruise: { power: 0.56, speed: 95 },
  tank: 6100,
  hull: boat({
    keel: -2.2,
    waterline: -1.25,
    bow: -7.85,
    step: 0.6,
    stern: 11.6,
    beam: 2.64,
    floats: [{ at: [13.07, -0.72, 0.1], area: 1.2 }],
    landing: 60,
  }),
};

export const AIRFRAMES = { propeller, seaplane, scooper, jet } as const satisfies Record<
  string,
  Airframe
>;
export type AircraftModel = keyof typeof AIRFRAMES;
export const MODELS = Object.keys(AIRFRAMES) as AircraftModel[];
