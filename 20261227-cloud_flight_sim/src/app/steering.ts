import { clamp, lerp, ramp } from '../math.ts';
import type { Airframe } from '../sim/airframe.ts';
import type { Controls } from '../sim/control.ts';
import { type Aircraft, bodyAxes, instruments } from '../sim/flight.ts';

/** Where the thumb is: each axis in [-1, 1], x to the right, y towards the player. */
export type Thumb = { x: number; y: number };

/** Share of the travel that means nothing, and how much more once the thumb is all the way along the other axis. */
const SLACK = { least: 0.07, across: 0.13 };
/** A full turn takes as many g as this share of what the aircraft can pull, up to what assist keeps level. */
const EFFORT = { share: 0.14, most: 2.9 };
/** The bank of a full turn that a light aircraft pulls as hard as possible, in radians. */
const PULLED = 1.35;
/** Radians per second of roll for each radian of bank that is missing, in a light aircraft. */
const EAGERNESS = 4;
/** Bank below which assist levels the wings of an aircraft that nobody steers. */
const LEVEL = 0.3;
/** Height of the canopy's direction at which the aircraft is on its back, whatever turn it is in. */
const INVERTED = -0.33;

/** One axis of the thumb: finer near the centre, and still while the thumb only means the other axis. */
function axis(value: number, other: number) {
  const slack = SLACK.least + SLACK.across * Math.min(Math.abs(other), 1);
  const v = clamp((Math.abs(value) - slack) / (1 - slack));
  return Math.sign(value) * v * (0.4 + 0.6 * v) || 0;
}

/** The bank that a sideways thumb asks for in level flight at most, in radians. */
export const steepest = ({ limits }: Airframe) =>
  Math.acos(1 / Math.min(1 + EFFORT.share * limits.pull, EFFORT.most));

/**
 * Turns a thumb into controls. Its x asks for a bank rather than for a rate of roll, so letting go levels the
 * wings, and for a turn on the water. Its y is that of any stick.
 *
 * On the way over the top or straight down, there is no bank to speak of. There, x rolls the aircraft instead,
 * and a loop that is still being pulled stays in its plane.
 */
export function steer(
  thumb: Thumb,
  craft: Aircraft,
  airframe: Airframe,
): Pick<Controls, 'pitch' | 'roll' | 'yaw'> {
  const [x, pitch] = [axis(thumb.x, thumb.y), axis(thumb.y, thumb.x)];
  const { bank } = instruments(craft);
  const { forward, up } = bodyAxes(craft.attitude);

  // Pulling as well means a tight turn. The further that has climbed, the further over it leans.
  const { response, limits } = airframe;
  const pulling = Math.max(pitch, 0);
  const climb = Math.max(Math.asin(clamp(forward[1], -1, 1)), 0);
  const tight = lerp(steepest(airframe), PULLED, response) + climb;
  const turn = clamp(x * (1 + pulling), -1, 1) * lerp(steepest(airframe), tight, pulling);
  const looping = x === 0 && pulling > 0 && up[1] < INVERTED;
  let missing = (looping ? Math.PI : turn) - bank;
  if (Math.abs(missing) > Math.PI) missing -= Math.sign(missing) * 2 * Math.PI;
  // The short way round, but not for long against the thumb.
  if (missing * x < 0 && Math.abs(missing) > 1) missing += Math.sign(x) * 2 * Math.PI;

  const level = x === 0 && Math.abs(bank) < LEVEL;
  const towards = level ? 0 : clamp((missing * EAGERNESS * response) / limits.roll, -1, 1);
  const upright = x === 0 ? 1 : lerp(1, ramp(INVERTED, -0.1, up[1]), clamp(5 * pulling));
  // Hands off, it turns upright at almost any angle.
  const [none, all] = x === 0 && pitch === 0 ? [0.999, 0.98] : [0.94, 0.75];
  const known = ramp(none, all, Math.abs(forward[1])) * upright;
  return {
    pitch,
    roll: lerp(x, towards, known) * (1 - craft.settled),
    yaw: x * craft.settled,
  };
}
