import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { clamp } from '../math.ts';
import type { Airloads, Deflections } from './aerodynamics.ts';
import type { Airframe } from './airframe.ts';

/** Pilot inputs. Axes are in [-1, 1], throttle and brake in [0, 1]. */
export type Controls = {
  /** Positive pulls the nose up. */
  pitch: number;
  /** Positive rolls right. */
  roll: number;
  /** Positive yaws right. */
  yaw: number;
  throttle: number;
  /** On top of full throttle, where there is one. */
  afterburner: boolean;
  brake: number;
  /** Opens the water tanks, where there are any. */
  drop: boolean;
};

export const GRAVITY = 9.81;

/** What the instruments of an aircraft tell its flight computer. Angles are in radians. */
export type Sensors = {
  speed: number;
  /** Angle of attack, and sideslip, positive while moving to the right of the nose. */
  alpha: number;
  beta: number;
  /** Acceleration across the direction of flight, up and to the right, in g. */
  load: number;
  side: number;
  /** The load without what the elevator has added just now, which pushes the other way at first. */
  steady: number;
  /** Load factor that the airspeed alone allows. */
  reserve: number;
  /** Slope of the climb that the engine can keep up at this speed. */
  excess: number;
  /** Height of the right wing and the canopy: the vertical parts of those axes. */
  right: number;
  up: number;
  /** Rate of roll either way, in rad/s. */
  rolling: number;
  /** Steepness of the flight path, and the vertical part of the lift. */
  climb: number;
  lift: number;
  /** Radians of angle of attack for one more g. */
  alphaPerG: number;
};

/** Load factor in g, roll rate in rad/s and sideslip in radians: positive right, as the rudder. */
export type Demand = { load: number; roll: number; slip: number };

/** How far the nose may go below the direction of flight, as a share of how far above. */
const PUSHOVER = 0.85;
/** Sharpness of the response, per second. */
const FOLLOW = { alpha: 8, slip: 5, rates: [15, 11, 20] as Vec3 };

/** The load factors that the wing and the airframe's limits allow at present. */
export function envelope({ limits }: Airframe, { steady, alpha, alphaPerG }: Sensors) {
  return {
    push: Math.min(
      Math.max(limits.push, steady + (-PUSHOVER * limits.alpha - alpha) / alphaPerG),
      0,
    ),
    pull: Math.max(Math.min(limits.pull, steady + (limits.alpha - alpha) / alphaPerG), 0),
  };
}

/** 1 in a steady bank, also when assist holds the wings there against the stick, and 0 in a fast roll. */
const steadiness = ({ limits }: Airframe, { roll }: Controls, { rolling }: Sensors) =>
  clamp(1 - 2 * Math.min(Math.abs(roll), rolling / limits.roll));

/**
 * The stick asks for load factor and roll rate, the rudder for sideslip. Centred, the
 * stick keeps the bank and the steepness of the flight path, with the extra lift that a turn needs, up to 3 g;
 * banked beyond that, the nose sinks.
 */
export function stickDemand(airframe: Airframe, controls: Controls, sensors: Sensors): Demand {
  const { push, pull } = envelope(airframe, sensors);
  const slope = Math.cos(sensors.climb);
  const bank = slope > 1e-3 ? clamp(sensors.lift / slope, -1, 1) : 0;
  const { pitch, roll } = controls;
  // While rolling, there is no turn to hold up yet, and pulling would make the nose wander.
  const turning = bank > 0 ? steadiness(airframe, controls, sensors) : 0;
  const extra = (1 / Math.max(bank * bank, 0.11) - 1) * turning;
  const hold = clamp(slope * bank * (1 + extra), push, pull * 0.75);
  // Without rolling against it, the bank would grow in a climbing turn, and shrink in a descending one.
  const winding =
    (hold * GRAVITY * sensors.right * Math.sin(sensors.climb)) / Math.max(slope ** 2, 0.1);
  const against = (winding / Math.max(sensors.speed, 25)) * turning * (1 - Math.abs(pitch));
  // The wing that a roll pushes down, or a slip holds back, would stall first.
  const strained = clamp(sensors.alpha / airframe.limits.alpha, 0, 1);
  return {
    load: hold + (pitch > 0 ? pitch * (pull - hold) : pitch * (hold - push)),
    roll: roll * airframe.limits.roll * (1 - 0.5 * strained * strained) + against,
    slip: controls.yaw * airframe.limits.slip * (1 - 0.8 * strained * strained),
  };
}

/**
 * Incremental dynamic inversion: compares the rotation that the demand calls for with the present
 * one, and moves each surface from where it is by just what closes the gap. Whatever else turns the
 * aircraft is part of `spin`, the measured angular acceleration, so nothing has to be trimmed.
 */
export function invert(
  airframe: Airframe,
  sensors: Sensors,
  demand: Demand,
  state: {
    /** Direction of flight, rates and angular acceleration in body axes. */
    flow: Vec3;
    rates: Vec3;
    spin: Vec3;
    surfaces: Deflections;
    authority: Airloads['authority'];
    alphaLimit: number;
    /** At present, with what is in the tanks. */
    inertia: Vec3;
  },
  /** Rates that a hull on the water asks for instead, and how much they count, from 0 to 1. */
  afloat: { rates: Vec3; grip: number },
): Deflections {
  const { alpha, beta, load, side, steady, alphaPerG } = sensors;
  const { flow, rates, spin, authority, alphaLimit, inertia } = state;
  const { response } = airframe;
  const speed = Math.max(sensors.speed, 25);
  const target = clamp(
    alpha + (demand.load - steady) * alphaPerG,
    -PUSHOVER * alphaLimit,
    alphaLimit,
  );
  // Following the curve of the flight path keeps the angles to the air as they are.
  const pitching =
    ((load - sensors.lift) * GRAVITY) / speed +
    clamp((target - alpha) * FOLLOW.alpha * response, -3, 3);
  const yawing =
    ((side - sensors.right) * GRAVITY) / speed +
    clamp((beta + demand.slip) * FOLLOW.slip * response, -2, 2);
  const turn: Vec3 = [clamp(pitching, -3, 3), -clamp(yawing, -2, 2), 0];
  // Rolling about the direction of flight, not the nose, does not turn one angle into the other.
  const roll = demand.roll - vec3.dot(turn, flow);
  const wanted = vec3.lerp(vec3.addScaled(turn, flow, roll), afloat.rates, afloat.grip);
  const move = (axis: 0 | 1 | 2, sign: number, present: number, moment: number) => {
    const missing = (wanted[axis] - rates[axis]) * FOLLOW.rates[axis] * response - spin[axis];
    const grip = Math.max(moment / inertia[axis], 0.5);
    return clamp(present + (sign * missing) / grip, -1, 1);
  };
  return {
    pitch: move(0, 1, state.surfaces.pitch, authority.pitch),
    yaw: move(1, -1, state.surfaces.yaw, authority.yaw),
    roll: move(2, -1, state.surfaces.roll, authority.roll),
  };
}
