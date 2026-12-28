import type { Vec3 } from '../linear/vec3.ts';
import { type Airframe, aspectRatio } from './airframe.ts';

/** Deflection of the control surfaces in [-1, 1], signed like the pilot's inputs. */
export type Deflections = { pitch: number; roll: number; yaw: number };

/**
 * A piece of wing, tail or fuselage that meets the air on its own. Positions are in metres from the
 * centre of gravity in body axes: +x right, +y up, -z nose.
 */
export type Surface = {
  /** Where the lift acts, a quarter of the chord behind the leading edge. */
  at: Vec3;
  /** Direction of positive lift, a unit vector across the nose. */
  normal: Vec3;
  area: number;
  chord: number;
  /** Aspect ratio of the whole wing or tail that this is a piece of. */
  aspect: number;
  /** Angle that the surface is set at, camber included, in radians. */
  incidence: number;
  /** Angle of attack at which the flow separates. */
  stall: number;
  /** What moves it, and by how much full deflection changes its angle of attack. */
  control?: { axis: keyof Deflections; effect: number };
  /** Lies in the downwash of the wing. */
  behindWing?: boolean;
  /** Share of the surface in the slipstream of the propeller. */
  inSlipstream?: number;
};

export type Airflow = {
  /** Velocity through the air and rotation, in body axes. */
  velocity: Vec3;
  rates: Vec3;
  density: number;
  /** Extra speed of the air behind the propeller. */
  slipstream: number;
  /** Angle of attack that the flaps add to that of the wing, in radians. */
  flaps: number;
};

export type Airloads = {
  force: Vec3;
  moment: Vec3;
  /** Moment about its own axis that full deflection of each control adds, always positive. */
  authority: Deflections;
  /** Newtons of lift per radian of angle of attack, and the part of the lift that the elevator makes. */
  liftSlope: number;
  elevatorLift: number;
  /** Moment per radian that turns the nose back into the wind. */
  stability: number;
  /** How much of the wing is stalled, from 0 to 1. */
  separation: number;
};

/** Normal force coefficient of a plate square to the flow. */
const PLATE = 1.7;
/** Radians over which the flow separates. */
const STALL_WIDTH = 0.035;

/** Lift per radian of a wing with the given aspect ratio (Helmbold). */
export const liftSlope = (aspect: number) =>
  (2 * Math.PI * aspect) / (2 + Math.sqrt(4 + aspect * aspect));

/** From 0 for smooth flow to 1 for a stalled surface. */
const separated = (alpha: number, stall: number) =>
  1 / (1 + Math.exp((stall - Math.abs(alpha)) / STALL_WIDTH));

/**
 * Adds up the lift and drag of every surface, each in the airflow at its own place: a descending
 * wing meets the air at a steeper angle, which damps rolls and tips a stalled aircraft into a spin.
 * Beyond the stall a surface acts like a flat plate, which holds for any direction of the flow.
 */
export function airloads(airframe: Airframe, flow: Airflow, controls: Deflections): Airloads {
  const [vx, vy, vz] = flow.velocity;
  const [p, q, r] = flow.rates;
  const force: Vec3 = [0, 0, 0];
  const moment: Vec3 = [0, 0, 0];
  const authority = { pitch: 0, roll: 0, yaw: 0 };
  let slope = 0;
  let stability = 0;
  let elevatorLift = 0;
  let separation = 0;
  let wingLift = 0;

  const wingAspect = aspectRatio(airframe.wing);
  /** By how much the air behind the wing turns with it. */
  const downwash = (2 * liftSlope(wingAspect)) / (Math.PI * wingAspect);

  // Surfaces of the wing come first, since the tail flies in the air that they push down.
  for (const surface of airframe.surfaces) {
    const { at, normal, area, aspect, stall, control } = surface;
    const [x, y, z] = at;
    const [nx, ny, nz] = normal;
    const ux = vx + q * z - r * y;
    const uy = vy + r * x - p * z;
    const uz = vz + p * y - q * x;
    const ahead = -uz + flow.slipstream * (surface.inSlipstream ?? 0);
    const rising = ux * nx + uy * ny + uz * nz;
    const squared = ahead * ahead + rising * rising;
    const speed = Math.sqrt(squared);
    if (speed < 0.1) continue;

    const steepness = liftSlope(aspect);
    const flaps = !surface.behindWing && ny > 0.5 ? flow.flaps : 0;
    let alpha = Math.atan2(-rising, ahead) + surface.incidence + flaps;
    if (surface.behindWing) alpha -= (2 * wingLift) / (Math.PI * wingAspect);
    if (control) alpha += controls[control.axis] * control.effect;

    const stalled = separated(alpha - flaps, stall);
    const plate = PLATE * Math.sin(alpha);
    const attached = steepness * alpha * (1 - stalled);
    const lift = attached + stalled * plate * Math.cos(alpha);
    const drag =
      airframe.dragSkin +
      (attached * attached) / (0.85 * Math.PI * aspect) +
      stalled * plate * Math.sin(alpha);

    const pressure = 0.5 * flow.density * squared * area;
    // Unit vectors: lift is across the local flow, and drag along it. The nose points to -z.
    const [cos, sin] = [ahead / speed, rising / speed];
    const up = pressure * (lift * cos - drag * sin);
    const back = pressure * (lift * sin + drag * cos);
    const fx = nx * up;
    const fy = ny * up;
    const fz = nz * up + back;
    // The lift of a stalled surface moves back to its middle, which drops the nose.
    const arm = z + stalled * surface.chord * 0.25;
    force[0] += fx;
    force[1] += fy;
    force[2] += fz;
    moment[0] += y * fz - arm * fy;
    moment[1] += arm * fx - x * fz;
    moment[2] += x * fy - y * fx;

    const stiffness = pressure * steepness * (1 - stalled);
    if (control) {
      const push = stiffness * control.effect;
      if (control.axis === 'pitch') {
        authority.pitch -= arm * ny * push;
        elevatorLift += ny * push * controls.pitch;
      }
      if (control.axis === 'yaw') authority.yaw -= arm * nx * push;
      if (control.axis === 'roll') authority.roll -= (x * ny - y * nx) * push;
    }
    slope += stiffness * ny;
    stability += arm * stiffness * ny * (surface.behindWing ? 1 - downwash : 1);
    if (!surface.behindWing && ny > 0.5) {
      const share = area / airframe.wing.area;
      wingLift += attached * share;
      separation += stalled * share;
    }
  }
  return { force, moment, authority, liftSlope: slope, elevatorLift, stability, separation };
}
