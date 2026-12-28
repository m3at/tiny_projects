import type { Surface } from './aerodynamics.ts';

/** What sets one aircraft apart from another. SI units. */
export type Airframe = {
  mass: number;
  /** Moments of inertia about the pitch, yaw and roll axes. */
  inertia: [pitch: number, yaw: number, roll: number];
  wing: Wing;
  /** Every piece that meets the air, those of the wing first. */
  surfaces: Surface[];
  /** Drag coefficient of the surfaces' skin. */
  dragSkin: number;
  /** Areas that would have the same drag: of the body, of the airbrake, and near Mach 1. */
  dragArea: { body: number; brake: number; wave: number };
  /** Thrust in newtons at sea level for engine power in [0, 1] and speed. */
  thrust: (power: number, speed: number) => number;
  /** Area of the propeller's disc, 0 without one. */
  disc: number;
  /** Torque per newton of thrust from fully turned nozzles, in metres. */
  vectoring: number;
  /** Thrust in newtons at sea level that the afterburner adds, 0 without one. */
  afterburner: number;
  /** Computers fly it even without assist, as they do in modern fighters. */
  flyByWire: boolean;
  /** What the control laws allow: load factors in g, angle of attack, sideslip and roll in rad/s. */
  limits: { push: number; pull: number; alpha: number; slip: number; roll: number };
  /** Power that the engine starts at, and the speed it gives. */
  cruise: { power: number; speed: number };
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
  dragArea: { body: 0.12, brake: 1.1, wave: 0 },
  thrust: propellerThrust(1_900_000, 21_000),
  disc: 3.9,
  vectoring: 0,
  afterburner: 0,
  flyByWire: false,
  limits: { push: -6, pull: 14, alpha: 0.285, slip: 0.4, roll: 3.14 },
  cruise: { power: 0.5, speed: 155 },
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
  dragArea: { body: 0.3, brake: 1.9, wave: 0.95 },
  thrust: (power) => 95_000 * power ** 1.5,
  afterburner: 285_000,
  disc: 0,
  vectoring: 2.2,
  flyByWire: true,
  limits: { push: -6, pull: 21.5, alpha: 0.47, slip: 0.3, roll: 3.5 },
  cruise: { power: 0.55, speed: 280 },
};

export const AIRFRAMES = { propeller, jet } as const;
export type AircraftModel = keyof typeof AIRFRAMES;
