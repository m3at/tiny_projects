import type { Quat } from '../linear/quat.ts';
import * as quat from '../linear/quat.ts';
import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { clamp, lerp, ramp } from '../math.ts';
import { airloads, type Deflections, liftSlope } from './aerodynamics.ts';
import { helm, rideWater, ridingAngle, settling, workTanks } from './afloat.ts';
import { type Airframe, aspectRatio } from './airframe.ts';
import { assist, rescuePower, type Surroundings } from './assist.ts';
import { type Controls, GRAVITY, invert, type Sensors, stickDemand } from './control.ts';
import { heightAt, hullLoads, type Plane } from './hull.ts';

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
  /** Assist started the climb, over land or rid of a load, and ends it too. */
  lifted: boolean;
  /** Seconds of flight, which drives the turbulence pattern. */
  time: number;
  /** How deep the hull is in the water: 0 in the air, 1 afloat at rest. */
  immersion: number;
  /** Speed in m/s at which the hull last hit the water, fading within a second. */
  impact: number;
  /** Water on board as a share of what fits, and what flows in, or out when negative, per second. */
  tank: number;
  flow: number;
  /** How far the doors of the tanks are open, and the probes that fill them are out, from 0 to 1. */
  doors: number;
  probes: number;
  /** From 0 in flight to 1 on the water, fading within a second after the hull has left it. */
  settled: number;
  /** The sea below, without the jumps between one measurement and the next. */
  sea?: Plane;
  /** How much of the airbrake assist uses to land. */
  slowing: number;
  /** What a seaplane has just hit too hard to go on. */
  hit?: 'ground' | 'water';
};

export type { Plane as Sea } from './hull.ts';

export type Conditions = Omit<Surroundings, 'altitude' | 'sea'> & {
  assist: boolean;
  /** How rough the air is: 1 within an ordinary cloud, more in a great storm. */
  turbulence: number;
  /** How fast the air rises, in m/s. */
  updraught: number;
  sea?: Plane;
  /** The land below, where a hull may touch it. */
  land?: Plane;
};

const MAX_STEP = 1 / 240;
/** How fast control surfaces follow the pilot or the computer, per second. */
const SERVO = 40;
/** Speed in m/s at sea level above which a pilot lacks the strength for full elevator. */
const STRENGTH = 82;
/** How fast the trim of a flying boat follows, per second, and the load factors in reach at which its nose sinks. */
const TRIMMING = 2.5;
const SINKING = [1, 2] as const;
/** Share of the rudder's travel that the pedals of the trainer use. */
const PEDALS = 0.45;
/** Share of the rudder's travel that works against each rad/s of yaw. */
const YAW_DAMPER = 0.3;
/** Angle of attack that a full pull reaches in a fighter without assist, in radians. */
const POST_STALL = 1.2;
/** Cruising speed in m/s from which on gusts have their full strength. */
const FAST = 155;
/** Power below which engines hold the aircraft back. */
const IDLING = 0.4;
/** Thrust of reversed propellers on the water as a share of the thrust ahead, and the speed in m/s backwards at which it ends. */
const REVERSE = { thrust: 0.35, speed: 3 };
/** Seconds in which the measured sea replaces the expected one: a fast hull cuts through what a slow one rides. */
const SEA_LAG = { slow: 0.12, fast: 0.4 };
/** Metres over which the slope of a wave can be trusted. */
const NEARBY = 40;
/** Metres above the sea at which a hull is out of reach of the waves. */
const CLEAR = 15;
/** Load factor in g that dropping all the water in a second would add. */
const LEAP = 1.3;
/** What a hull does not survive: m/s into the water, bank and dive in radians, m/s over land, metres into it. */
const FRAGILE = { closing: 10, bank: 0.9, dive: -0.4, sliding: 24, buried: 1 };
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
    immersion: 0,
    impact: 0,
    tank: 0,
    flow: 0,
    doors: 0,
    probes: 0,
    settled: 0,
    slowing: 0,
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

/** Height of the sea at a place. After a jump, the slope of a wave elsewhere says nothing about it. */
const seaAt = (known: Plane, at: Vec3) =>
  Math.hypot(at[0] - known.x, at[2] - known.z) < NEARBY ? heightAt(known, at) : known.height;

/** Moves the known plane of the sea along with the aircraft, and towards what was measured last. */
function followSea(craft: Aircraft, measured: Plane, dt: number) {
  const [x, , z] = craft.position;
  const height = seaAt(measured, craft.position);
  const known = craft.sea ?? { ...measured, x, z, height };
  const cutting = ramp(6, 30, vec3.length(craft.velocity));
  const share = Math.min(dt / lerp(SEA_LAG.slow, SEA_LAG.fast, cutting), 1);
  const before = lerp(seaAt(known, craft.position), known.height, cutting);
  craft.sea = {
    x,
    z,
    height: lerp(before, height, share),
    slope: [
      lerp(known.slope[0], measured.slope[0], share),
      lerp(known.slope[1], measured.slope[1], share),
    ],
  };
  return craft.sea;
}

/** Metres that an aircraft without a hull starts above one that floats. */
const LAUNCH = 12;

/**
 * Another aircraft in the place of `craft`: already at its own cruise along the same flight path, or resting
 * where that one does.
 */
export function successor(craft: Aircraft, from: Airframe, to: Airframe): Aircraft {
  const { attitude, velocity, settled } = craft;
  const [x, y, z] = craft.position;
  const [old, hull] = [from.hull, to.hull];
  if (settled > 0 && old && hull) {
    const lift = old.waterline - hull.waterline;
    return {
      ...createAircraft([x, y + lift, z], 0, to.cruise),
      ...{ attitude, velocity, settled, power: 0 },
    };
  }
  // What hardly moves goes where its nose points, and does not dive because it was sinking.
  const [ahead, , back] = vec3.add(velocity, bodyAxes(attitude).forward);
  const steepness = velocity[1] / Math.max(vec3.length(velocity), to.cruise.speed);
  const { bank } = instruments(craft);
  const next = createAircraft([x, y + (settled && LAUNCH), z], 0, to.cruise);
  next.attitude = quat.fromAttitude(Math.atan2(ahead, -back), Math.asin(steepness), -bank);
  next.velocity = vec3.scale(bodyAxes(next.attitude).forward, to.cruise.speed);
  return next;
}

/** What the sea and a beach do to a hull, and what that leaves behind in the state of the aircraft. */
function meetWater(
  craft: Aircraft,
  airframe: Airframe,
  body: { mass: number; inertia: Vec3 },
  { sea: measured, land }: Conditions,
  dt: number,
) {
  const { hull, wing } = airframe;
  if (!hull || !measured) return undefined;
  const sea = followSea(craft, measured, dt);
  craft.impact *= Math.exp(-4 * dt);
  const before = craft.immersion;
  craft.immersion = 0;
  craft.settled = Math.max(craft.settled - 2 * dt, 0);
  craft.hit = undefined;
  const height = craft.position[1] - sea.height;
  if (height > CLEAR && (!land || craft.position[1] > land.height + CLEAR)) return undefined;

  const axes = bodyAxes(craft.attitude);
  const { velocity } = craft;
  // Rising air does not take the water along.
  const through: Vec3 = [
    vec3.dot(velocity, axes.right),
    vec3.dot(velocity, axes.up),
    -vec3.dot(velocity, axes.forward),
  ];
  const loads = hullLoads(hull, airframe.mass, { ...craft, ...body, through, axes }, sea, land, dt);
  const { immersion, closing, aground } = loads;
  craft.immersion = immersion;
  if (immersion + aground > 0) craft.settled = 1;
  if (before === 0 && immersion > 0) craft.impact = Math.max(craft.impact, closing);

  const { speed, bank, pitch } = instruments(craft);
  const lowTip = height + wing.height - Math.abs(axes.right[1]) * (wing.span / 2);
  const over = pitch < FRAGILE.dive || Math.abs(bank) > FRAGILE.bank;
  const caught = lowTip < -0.4 && speed > FRAGILE.sliding;
  if (craft.impact > FRAGILE.closing || (immersion > 0.15 && over) || caught) craft.hit = 'water';
  if (aground > FRAGILE.buried || (aground > 0 && (over || speed > FRAGILE.sliding))) {
    craft.hit = 'ground';
  }
  return loads;
}

function integrate(
  craft: Aircraft,
  airframe: Airframe,
  controls: Controls,
  dt: number,
  conditions: Conditions,
) {
  const { limits, dragArea, hull } = airframe;
  const load = craft.tank * airframe.tank;
  const mass = airframe.mass + load;
  const inertia = vec3.scale(airframe.inertia, 1 + (0.5 * load) / airframe.mass);
  const { right, up, forward } = bodyAxes(craft.attitude);
  const { rates, surfaces } = craft;
  const weight = mass * GRAVITY;
  craft.time += dt;

  const shudder = craft.stalled ? 1 : 0;
  // Slower aircraft cross gusts more slowly, and have lighter controls.
  const pace = Math.min(airframe.cruise.speed / FAST, 1);
  const gust = gusts(craft.time, conditions.turbulence * pace, shudder);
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
  const flaps =
    hull && airframe.wing.flaps
      ? airframe.wing.flaps * ramp(hull.landing, 0.6 * hull.landing, speed)
      : 0;
  const loads = airloads(
    airframe,
    {
      velocity: [vx - gust.velocity[0], vy - gust.velocity[1], vz],
      rates: [rates[0], rates[1], rates[2] + gust.roll],
      density,
      slipstream,
      flaps,
    },
    surfaces,
  );
  const { force, moment, authority } = loads;
  craft.stalled = loads.separation > 0.4 && craft.settled === 0;

  // Nozzles that turn with the stick keep a fighter agile when it is too slow for its tail.
  const swivel = thrust * airframe.vectoring;
  authority.pitch += swivel;
  authority.yaw += swivel;
  moment[0] += swivel * surfaces.pitch - thrust * airframe.thrustLine;
  moment[1] -= swivel * surfaces.yaw;

  // Compressed air piles up in front of anything near the speed of sound.
  const wave = clamp((speed / SOUND - 0.92) / 0.2, 0, 1);
  const brake = Math.max(controls.brake, craft.slowing);
  // Without power, the air has to turn the propellers.
  const idling = ramp(IDLING, 0, craft.power) ** 2;
  const resistance =
    dragArea.body + dragArea.idle * idling + dragArea.brake * brake + dragArea.wave * wave;
  const drag = 0.5 * density * speed * resistance;
  force[0] -= drag * vx;
  force[1] -= drag * vy;
  force[2] -= drag * vz + thrust;
  // Across the direction of flight, thrust counts as well, and drag does not.
  const wingLoad = (vy * force[2] - vz * force[1]) / Math.max(Math.hypot(vy, vz), 0.1) / weight;
  const excess = vec3.dot(force, through) / speed / weight;
  const elevatorLoad = loads.elevatorLift / weight;
  craft.elevatorLoad += (elevatorLoad - craft.elevatorLoad) * Math.min(dt * 2.5, 1);

  const turn = helm(airframe, controls, speed);
  const floating = conditions.sea && meetWater(craft, airframe, { mass, inertia }, conditions, dt);
  // Water that is taken in has to be brought up to speed, and propellers can push backwards once the hull is down.
  const taken = workTanks(craft, airframe, controls, speed, dt);
  const reverse = craft.settled === 1 ? controls.brake * REVERSE.thrust : 0;
  force[2] += taken + reverse * airframe.thrust(1, 0) * clamp(1 - vz / REVERSE.speed);
  if (floating) {
    for (const axis of [0, 1, 2] as const) {
      force[axis] += floating.force[axis];
      moment[axis] += floating.moment[axis];
    }
  }
  // Slams are too short to be felt in full.
  const felt = force[1] / weight;
  craft.load = craft.settled > 0 ? craft.load + (felt - craft.load) * Math.min(dt * 12, 1) : felt;

  const [ix, iy, iz] = inertia;
  const [p, q, r] = rates;
  const spin: Vec3 = [
    (moment[0] - (iz - iy) * q * r) / ix,
    (moment[1] - (ix - iz) * r * p) / iy,
    (moment[2] - (iy - ix) * p * q) / iz,
  ];

  if (floating && craft.immersion + floating.aground > 0) {
    // A rudder in the water, helped by the propellers, turns the hull no matter what the keel resists.
    const reach = clamp(speed / 3 + craft.power + controls.brake) * airframe.response * 2;
    spin[1] = clamp((-turn - q) * 5 * airframe.response, -reach, reach);
  }

  const climb = Math.asin(clamp(course[1] / speed, -1, 1));
  const lift = vec3.normalize(vec3.cross(right, course));
  const sensors: Sensors = {
    speed,
    alpha: Math.atan2(-vy, -vz),
    beta: Math.asin(clamp(vx / speed, -1, 1)),
    load: wingLoad,
    side: force[0] / weight,
    steady: wingLoad - elevatorLoad + craft.elevatorLoad,
    reserve:
      (0.5 *
        density *
        speed *
        speed *
        airframe.wing.area *
        liftSlope(aspectRatio(airframe.wing)) *
        (limits.alpha + flaps)) /
      weight,
    excess,
    right: right[1],
    up: up[1],
    rolling: Math.abs(rates[2]),
    climb,
    lift: lift[1],
    alphaPerG: weight / Math.max(loads.liftSlope, weight * 0.5),
  };

  // Cables: the faster the air, the less of their travel the pilot has the strength for.
  const strength = airframe.response * Math.min((STRENGTH * pace) ** 2 / (speed * speed * air), 1);
  const pitch = Math.asin(clamp(forward[1], -1, 1));
  let throttle = controls.throttle;
  let wanted: Deflections;
  if (conditions.assist || airframe.flyByWire) {
    let demand = stickDemand(airframe, controls, sensors);
    if (conditions.assist) {
      // Rid of its load, an aircraft leaps up, unless it is told not to.
      demand.load += Math.max(-craft.flow, 0) * LEAP;
      const sea = hull && conditions.ground <= 0 ? craft.sea?.height : undefined;
      const surroundings = { ...conditions, sea, altitude: craft.position[1] };
      const helped = assist(airframe, demand, controls, sensors, surroundings, craft);
      demand = helped.demand;
      craft.recovering = helped.recovering && craft.settled === 0;
      craft.lifted = helped.lifted;
      craft.slowing = helped.slowing;
      throttle *= 1 - helped.slowing;
      if (craft.settled === 0) {
        throttle = Math.max(
          throttle,
          rescuePower(airframe, sensors, surroundings, craft.recovering),
        );
      }
      // Climbing over land takes engine power as well, or the speed would not last to the top.
      if (craft.lifted && conditions.rise > 0) {
        throttle = Math.max(throttle, ramp(0, 0.15, sensors.climb));
      }
      if (craft.probes > 0.5) throttle = Math.max(throttle, ramp(44, 34, speed));
    } else {
      craft.recovering = craft.lifted = false;
      craft.slowing = 0;
    }
    // Pulling all the way overrides the limit on the angle of attack.
    const beyond = !conditions.assist && controls.pitch > 0.97;
    if (beyond) demand.load = limits.pull;
    const riding = rideWater(airframe, controls, sensors, { pitch, turn, settled: craft.settled });
    wanted = invert(
      airframe,
      sensors,
      demand,
      {
        flow: [vx / speed, vy / speed, vz / speed],
        rates,
        spin,
        surfaces,
        authority,
        alphaLimit: beyond ? POST_STALL : limits.alpha,
        inertia,
      },
      riding,
    );
    // Without much air over them, there is nothing for the surfaces to do.
    const still = riding.grip * ramp(28, 10, speed) * (1 - craft.power);
    for (const axis of ['pitch', 'roll', 'yaw'] as const) {
      wanted[axis] = lerp(wanted[axis], controls[axis] * 0.5, still);
    }
    craft.trim = surfaces.pitch - controls.pitch * strength;
  } else {
    craft.recovering = craft.lifted = false;
    craft.slowing = 0;
    // The stick moves the elevator directly, and the trim holds the flight path.
    const { load } = stickDemand(airframe, { ...controls, pitch: 0 }, sensors);
    const curve = ((load - sensors.lift) * GRAVITY) / speed;
    if (hull && craft.settled === 0) {
      // It knows where the elevator has to rest, and gives up a climb that would end in a stall.
      const kept = lerp(1, ramp(...SINKING, sensors.reserve), ramp(0, 0.1, climb));
      const steeper = (load * kept - sensors.load) * sensors.alphaPerG;
      const missing = loads.stability * steeper - spin[0] * ix;
      const rest = surfaces.pitch + missing / Math.max(authority.pitch, weight);
      if (!craft.stalled) craft.trim = lerp(craft.trim, rest, Math.min(dt * TRIMMING, 1));
    } else if (controls.pitch === 0 || (hull && controls.pitch > 0)) {
      // On the water it holds the nose up instead, or full power would push that under. It leaves a
      // pull alone until the hull is fast enough to fly.
      const missing = hull
        ? (ridingAngle(airframe, controls, sensors, pitch) - pitch) * 3
        : (load - sensors.load) * 0.25;
      const share = controls.pitch === 0 ? 1 : 1 - settling(airframe, speed);
      craft.trim += clamp(missing, -0.3, 0.3) * share * strength * dt;
    }
    craft.trim = clamp(craft.trim, -0.6, 0.6);
    wanted = {
      // A hull that skips would throw the nose up and down. Turning needs some of that, though.
      pitch: clamp(craft.trim + (controls.pitch - (hull ? rates[0] - curve : 0)) * strength, -1, 1),
      roll: controls.roll * airframe.response,
      // Damped, or the tail would swing from side to side after every touch of the rudder.
      yaw: clamp(controls.yaw * PEDALS + (craft.stalled ? 0 : rates[1] * YAW_DAMPER), -1, 1),
    };
  }

  const spool = Math.min(dt * airframe.spool, 1);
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
