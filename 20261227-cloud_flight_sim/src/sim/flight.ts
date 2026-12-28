import type { Quat } from '../linear/quat.ts';
import * as quat from '../linear/quat.ts';
import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { clamp } from '../math.ts';
import { airloads, type Deflections, liftSlope } from './aerodynamics.ts';
import { type Airframe, aspectRatio } from './airframe.ts';
import { assist, rescuePower, type Surroundings } from './assist.ts';
import { type Controls, GRAVITY, invert, type Sensors, stickDemand } from './control.ts';

/** State of an aircraft. Body axes: +x right wing, +y up, -z nose. SI units. */
export type Aircraft = {
  position: Vec3;
  velocity: Vec3;
  attitude: Quat;
  /** Body rates: pitch up, yaw left, roll left (right-handed about x, y, z). */
  rates: Vec3;
  /** Where the control surfaces are, and where the elevator rests without the pilot. */
  surfaces: Deflections;
  trim: number;
  /** Smoothed output of the engine and its afterburner in [0, 1]. */
  power: number;
  afterburner: number;
  /** Load factor felt by the pilot, in g, and the smoothed part of it that the elevator makes. */
  load: number;
  elevatorLoad: number;
  stalled: boolean;
  /** Assist is flying out of a near stall. */
  recovering: boolean;
  /** Assist started the climb, to clear land, and ends it too. */
  lifted: boolean;
  /** Seconds of flight, which drives the turbulence pattern. */
  time: number;
};

export type Conditions = Omit<Surroundings, 'altitude'> & {
  assist: boolean;
  /** How rough the air is: 1 within an ordinary cloud, more in a great storm. */
  turbulence: number;
  /** How fast the air rises, in m/s. */
  updraught: number;
};

const MAX_STEP = 1 / 240;
/** How fast control surfaces follow the pilot or the computer, and engines the throttle. */
const SERVO = 40;
const SPOOL = 2.5;
/** Speed in m/s at sea level above which a pilot lacks the strength for full elevator. */
const STRENGTH = 82;
/** Share of the rudder's travel that the pedals of the trainer use. */
const PEDALS = 0.45;
/** Share of the rudder's travel that works against each rad/s of yaw. */
const YAW_DAMPER = 0.3;
/** Angle of attack that a full pull reaches in a fighter without assist, in radians. */
const POST_STALL = 1.2;
/** Speed of sound in m/s. */
export const SOUND = 335;

/** Air density relative to sea level. */
const thinness = (altitude: number) => Math.exp(-altitude / 8500);

export function createAircraft(
  position: Vec3,
  heading: number,
  { speed, power }: Airframe['cruise'],
): Aircraft {
  return {
    position: [...position],
    velocity: [Math.sin(heading) * speed, 0, -Math.cos(heading) * speed],
    attitude: quat.fromAttitude(heading),
    rates: [0, 0, 0],
    surfaces: { pitch: 0, roll: 0, yaw: 0 },
    trim: 0,
    power,
    afterburner: 0,
    load: 1,
    elevatorLoad: 0,
    stalled: false,
    recovering: false,
    lifted: false,
    time: 0,
  };
}

export function bodyAxes(attitude: Quat) {
  return {
    right: vec3.transformQuat([1, 0, 0], attitude),
    up: vec3.transformQuat([0, 1, 0], attitude),
    forward: vec3.transformQuat([0, 0, -1], attitude),
  };
}

export function instruments(craft: Aircraft) {
  const { right, up, forward } = bodyAxes(craft.attitude);
  const [fx = 0, fy = 0, fz = 0] = forward;
  return {
    speed: vec3.length(craft.velocity),
    altitude: craft.position[1],
    climb: craft.velocity[1],
    heading: (Math.atan2(fx, -fz) + 2 * Math.PI) % (2 * Math.PI),
    pitch: Math.asin(clamp(fy, -1, 1)),
    /** Positive with the right wing down. */
    bank: Math.atan2(-right[1], up[1] ?? 1),
  };
}

export function stepFlight(
  craft: Aircraft,
  airframe: Airframe,
  controls: Controls,
  dt: number,
  conditions: Conditions,
) {
  const steps = Math.max(1, Math.ceil(dt / MAX_STEP));
  for (let i = 0; i < steps; i++) integrate(craft, airframe, controls, dt / steps, conditions);
}

/** Movement of the air, in body axes: gusts within clouds, and the shudder of a stalling wing. */
function gusts(time: number, turbulence: number, shudder: number) {
  const wave = (a: number, b: number) => (Math.sin(time * a) + Math.sin(time * b + 1.7)) * 0.5;
  const shake = shudder * Math.sin(time * 71);
  return {
    velocity: [wave(3.1, 5.3) * 3 * turbulence, wave(7.3, 11.9) * 5 * turbulence + shake * 3, 0],
    roll: wave(5.7, 12.7) * 0.5 * turbulence + shudder * Math.sin(time * 53) * 0.3,
  } as const;
}

function integrate(
  craft: Aircraft,
  airframe: Airframe,
  controls: Controls,
  dt: number,
  conditions: Conditions,
) {
  const { mass, inertia, limits, dragArea } = airframe;
  const { right, up, forward } = bodyAxes(craft.attitude);
  const { rates, surfaces } = craft;
  const weight = mass * GRAVITY;
  craft.time += dt;

  const shudder = craft.stalled ? 1 : 0;
  const gust = gusts(craft.time, conditions.turbulence, shudder);
  // Wings only know the air around them, so rising air takes the aircraft along.
  const course = vec3.subtract(craft.velocity, [0, conditions.updraught, 0]);
  const speed = Math.max(vec3.length(course), 0.1);
  const through: Vec3 = [vec3.dot(course, right), vec3.dot(course, up), -vec3.dot(course, forward)];
  const [vx, vy, vz] = through;
  const air = thinness(craft.position[1]);
  const density = 1.225 * air;

  // Engines breathe the same thin air as the wings, so top speed barely changes with height.
  const inflow = Math.max(-vz, 0);
  const reheat = airframe.afterburner * craft.afterburner;
  const thrust = (airframe.thrust(craft.power, inflow) + reheat) * air ** 0.8;
  const slipstream = airframe.disc
    ? Math.sqrt(inflow * inflow + (2 * thrust) / (density * airframe.disc)) - inflow
    : 0;
  const loads = airloads(
    airframe,
    {
      velocity: [vx - gust.velocity[0], vy - gust.velocity[1], vz],
      rates: [rates[0], rates[1], rates[2] + gust.roll],
      density,
      slipstream,
    },
    surfaces,
  );
  const { force, moment, authority } = loads;
  craft.stalled = loads.separation > 0.4;

  // Nozzles that turn with the stick keep a fighter agile when it is too slow for its tail.
  const swivel = thrust * airframe.vectoring;
  authority.pitch += swivel;
  authority.yaw += swivel;
  moment[0] += swivel * surfaces.pitch;
  moment[1] -= swivel * surfaces.yaw;

  // Compressed air piles up in front of anything near the speed of sound.
  const wave = clamp((speed / SOUND - 0.92) / 0.2, 0, 1);
  const resistance = dragArea.body + dragArea.brake * controls.brake + dragArea.wave * wave;
  const drag = 0.5 * density * speed * resistance;
  force[0] -= drag * vx;
  force[1] -= drag * vy;
  force[2] -= drag * vz + thrust;
  craft.load = force[1] / weight;
  const elevatorLoad = loads.elevatorLift / weight;
  craft.elevatorLoad += (elevatorLoad - craft.elevatorLoad) * Math.min(dt * 2.5, 1);

  const [ix, iy, iz] = inertia;
  const [p, q, r] = rates;
  const spin: Vec3 = [
    (moment[0] - (iz - iy) * q * r) / ix,
    (moment[1] - (ix - iz) * r * p) / iy,
    (moment[2] - (iy - ix) * p * q) / iz,
  ];

  const climb = Math.asin(clamp(course[1] / speed, -1, 1));
  const lift = vec3.normalize(vec3.cross(right, course));
  const sensors: Sensors = {
    speed,
    alpha: Math.atan2(-vy, -vz),
    beta: Math.asin(clamp(vx / speed, -1, 1)),
    load: craft.load,
    side: force[0] / weight,
    steady: craft.load - elevatorLoad + craft.elevatorLoad,
    reserve:
      (0.5 *
        density *
        speed *
        speed *
        airframe.wing.area *
        liftSlope(aspectRatio(airframe.wing)) *
        limits.alpha) /
      weight,
    right: right[1],
    up: up[1],
    climb,
    lift: lift[1],
    alphaPerG: weight / Math.max(loads.liftSlope, weight * 0.5),
  };

  // Cables: the faster the air, the less of their travel the pilot has the strength for.
  const strength = Math.min((STRENGTH * STRENGTH) / (speed * speed * air), 1);
  let throttle = controls.throttle;
  let wanted: Deflections;
  if (conditions.assist || airframe.flyByWire) {
    let demand = stickDemand(airframe, controls, sensors);
    if (conditions.assist) {
      const surroundings = { ...conditions, altitude: craft.position[1] };
      const helped = assist(airframe, demand, controls, sensors, surroundings, craft);
      demand = helped.demand;
      craft.recovering = helped.recovering;
      craft.lifted = helped.lifted;
      throttle = Math.max(throttle, rescuePower(sensors));
    } else {
      craft.recovering = craft.lifted = false;
    }
    // Pulling all the way overrides the limit on the angle of attack.
    const beyond = !conditions.assist && controls.pitch > 0.97;
    if (beyond) demand.load = limits.pull;
    wanted = invert(airframe, sensors, demand, {
      flow: [vx / speed, vy / speed, vz / speed],
      rates,
      spin,
      surfaces,
      authority,
      alphaLimit: beyond ? POST_STALL : limits.alpha,
    });
    craft.trim = surfaces.pitch - controls.pitch * strength;
  } else {
    craft.recovering = craft.lifted = false;
    // The stick moves the elevator directly, and a slow trim wheel holds the flight path.
    const { load } = stickDemand(airframe, { ...controls, pitch: 0 }, sensors);
    if (controls.pitch === 0) {
      craft.trim += clamp((load - craft.load) * 0.25, -0.3, 0.3) * strength * dt;
    }
    craft.trim = clamp(craft.trim, -0.6, 0.6);
    wanted = {
      pitch: clamp(craft.trim + controls.pitch * strength, -1, 1),
      roll: controls.roll,
      // Damped, or the tail would swing from side to side after every touch of the rudder.
      yaw: clamp(controls.yaw * PEDALS + (craft.stalled ? 0 : rates[1] * YAW_DAMPER), -1, 1),
    };
  }

  const spool = Math.min(dt * SPOOL, 1);
  craft.power += (throttle - craft.power) * spool;
  craft.afterburner += (Number(controls.afterburner) - craft.afterburner) * spool;
  for (const axis of ['pitch', 'roll', 'yaw'] as const) {
    surfaces[axis] += (wanted[axis] - surfaces[axis]) * Math.min(dt * SERVO, 1);
  }

  craft.velocity = vec3.addScaled(craft.velocity, right, (force[0] / mass) * dt);
  craft.velocity = vec3.addScaled(craft.velocity, up, (force[1] / mass) * dt);
  craft.velocity = vec3.addScaled(craft.velocity, forward, (-force[2] / mass) * dt);
  craft.velocity[1] = craft.velocity[1] - GRAVITY * dt;
  for (const axis of [0, 1, 2] as const) {
    craft.position[axis] += (craft.velocity[axis] ?? 0) * dt;
    rates[axis] = clamp(rates[axis] + spin[axis] * dt, -12, 12);
  }
  const angle = Math.hypot(...rates) * dt;
  if (angle > 1e-7) {
    const turn = quat.fromAxisAngle(vec3.normalize([...rates]), angle);
    craft.attitude = quat.normalize(quat.multiply(craft.attitude, turn));
  }
}
