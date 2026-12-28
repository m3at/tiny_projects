import {
  type Airframe,
  fin,
  flank,
  propellerThrust,
  strips,
  tailplane,
  type Wing,
} from './airframe.ts';

const cessnaWing: Wing = {
  area: 16.2,
  span: 10.9,
  root: 0.5,
  height: 0.9,
  back: -0.2,
  taper: 0.68,
  sweep: 0,
  // The high wing adds to the effect of the real 1.7 degrees.
  dihedral: 0.065,
  incidence: 0.065,
  washout: 0.03,
  stall: 0.3,
  aileron: { effect: 0.1, start: 0.5 },
};

// Built from the dimensions of a Cessna 172, whose published derivatives check the flight model.
export const cessna: Airframe = {
  mass: 1200,
  inertia: [1825, 2667, 1285],
  wing: cessnaWing,
  surfaces: [
    ...strips(cessnaWing),
    ...tailplane({
      at: [0.9, 0, 4.55],
      area: 1.65,
      chord: 1,
      aspect: 4,
      stall: 0.32,
      effect: 0.24,
    }),
    fin({ at: [0, 0.8, 4.7], area: 1.7, chord: 1.1, aspect: 1.9, stall: 0.4, effect: 0.15 }),
    flank(3, -1.5),
  ],
  dragSkin: 0.008,
  dragArea: { body: 0.32, idle: 0, brake: 0.6, wave: 0 },
  thrust: propellerThrust(119_000, 2400),
  spool: 2.5,
  thrustLine: 0,
  disc: 2.8,
  vectoring: 0,
  afterburner: 0,
  response: 1,
  flyByWire: false,
  limits: { push: -1.5, pull: 3.8, alpha: 0.24, slip: 0.25, roll: 1.2 },
  cruise: { power: 0.75, speed: 58 },
  tank: 0,
};
