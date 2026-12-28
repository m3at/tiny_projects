import type { Vec3 } from '../linear/vec3.ts';
import { clamp, lerp, ramp } from '../math.ts';
import type { Airframe } from './airframe.ts';
import { type Controls, GRAVITY, type Sensors } from './control.ts';
import type { Aircraft } from './flight.ts';

/**
 * Angle in radians at which a hull planes best, the least that keeps the bow out of the water, and what a
 * push asks for.
 */
const TRIM = { best: 0.085, least: 0.015, pressed: 0.03 };
/** How fast the nose comes down after a touchdown, in rad/s: any faster, and the wings let the hull drop. */
const LOWERING = 0.12;
/**
 * Share of the weight that the wings take while planing: less with the engine idling, to slow down, and more
 * than all of it once the hull is fast enough to fly.
 */
const WING_SHARE = { idle: 0.25, power: 0.7, fast: 2 };
/** Turns of a light aircraft on the water: rad/s when slow, and sideways g when fast. */
const TURNING = { slow: 0.75, fast: 0.5 };
/** Speeds in m/s between which the probes reach into the water: 90 to 200 km/h. */
export const SCOOPING = { from: 25, to: 55.6 };
/** Seconds that it takes to fill the tanks at 40 m/s, and to empty them. */
const FILLING = 10;
const EMPTYING = 2.3;

/** 1 below the speed at which the water is the floor for assist, fading to 0 where it is out of reach. */
export const settling = ({ hull }: Airframe, speed: number) =>
  hull ? ramp(hull.landing * 1.3, hull.landing, speed) : 0;

/** Rate of turn on the water in rad/s, positive to the right. */
export const helm = (airframe: Airframe, { yaw, roll }: Controls, speed: number) =>
  clamp(yaw + roll, -1, 1) *
  airframe.response *
  Math.min(TURNING.slow, (TURNING.fast * GRAVITY) / Math.max(speed, 1));

/** The angle that carries enough of the weight on the wings, within what suits the hull. */
export function ridingAngle(
  airframe: Airframe,
  { throttle }: Controls,
  { steady, alphaPerG, speed }: Sensors,
  pitch: number,
) {
  const powered = lerp(WING_SHARE.fast, WING_SHARE.power, settling(airframe, speed));
  const share = lerp(WING_SHARE.idle, powered, ramp(0, 0.4, throttle));
  return clamp(pitch + (share - steady) * alphaPerG, TRIM.least, TRIM.best);
}

/**
 * What assist does on the water in place of steering by load factor: the wings stay level, apart from a
 * slight lean into turns, and the hull rides at its best angle until the pilot pulls it off the water.
 */
export function rideWater(
  airframe: Airframe,
  controls: Controls,
  sensors: Sensors,
  { pitch, turn, settled }: { pitch: number; turn: number; settled: number },
): { rates: Vec3; grip: number } {
  const { reserve, speed } = sensors;
  const bank = Math.atan2(-sensors.right, sensors.up);
  const lean =
    ((clamp(controls.yaw + controls.roll, -1, 1) * 1.5) / airframe.wing.span) * ramp(5, 20, speed);
  const rest = ridingAngle(airframe, controls, sensors, pitch);
  const wanted =
    controls.pitch > 0
      ? lerp(rest, airframe.limits.alpha * 0.8, controls.pitch)
      : lerp(rest, TRIM.pressed, -controls.pitch);
  const pulling = clamp(controls.pitch * 3) * ramp(1.1, 1.35, reserve);
  return {
    rates: [clamp((wanted - pitch) * 3, -LOWERING, 0.6), -turn, (bank - lean) * 3],
    grip: settling(airframe, speed) * (1 - pulling) * settled,
  };
}

/** Moves probes, doors and water, and returns the newtons that it takes to speed up the water taken in. */
export function workTanks(
  craft: Aircraft,
  { tank }: Airframe,
  { drop, throttle, pitch, brake }: Controls,
  speed: number,
  dt: number,
) {
  if (tank === 0) return 0;
  // The probes hang low enough to stay in the water when the hull skips over a wave.
  const reached = craft.settled > 0;
  const scooping =
    reached &&
    speed > SCOOPING.from &&
    speed < SCOOPING.to &&
    craft.tank < 1 &&
    (throttle > 0.1 || pitch < -0.3) &&
    brake === 0 &&
    !drop;
  craft.probes = clamp(craft.probes + (scooping ? 2 : -1) * dt);
  craft.doors = clamp(craft.doors + (drop ? 4 : -3) * dt);
  const inwards = reached && craft.tank < 1 ? (craft.probes * speed) / 40 / FILLING : 0;
  const outwards = craft.tank > 0 ? craft.doors / EMPTYING : 0;
  craft.flow = inwards - outwards;
  craft.tank = clamp(craft.tank + craft.flow * dt);
  return inwards * tank * speed;
}
