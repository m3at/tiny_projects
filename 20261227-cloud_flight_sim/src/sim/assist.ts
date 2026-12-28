import { clamp } from '../math.ts';
import type { Airframe } from './airframe.ts';
import { type Controls, type Demand, envelope, GRAVITY, type Sensors } from './control.ts';

/** Where the aircraft is over the land. */
export type Surroundings = {
  altitude: number;
  /** Height of the surface below, in metres. */
  ground: number;
  /** Slope of the climb that clears the land straight ahead. */
  rise: number;
  /** The same for the easiest way out, turns included, at the last moment for a hard pull-up. */
  detour: number;
};

/** Bank and climb, in radians, below which letting go of the stick levels the aircraft. */
const NEARLY_LEVEL = { bank: 0.35, climb: 0.1 };
/** Height above the surface that dives end at, in metres. */
const SKIM = 11;
/** How gently dives flare out: the share of the height that is lost per second. */
const FLARE = 1.3;
/** Seconds that it takes to change where the lift points. */
const REACTION = 0.4;
/** Load factor in reach at which the engine helps, and the nose goes down: sooner in a climb. */
const SLOW = { engine: 2.6, nose: 1.3, climbing: 1.5 };

/** Engine power that keeps the aircraft from getting too slow. */
export const rescuePower = ({ reserve }: Sensors) =>
  clamp((SLOW.engine - reserve) / (SLOW.engine - SLOW.nose), 0, 1);

/**
 * Leaves the flying to the stick, apart from three things: almost level becomes level, a stall is
 * flown out of, and dives end just above the surface. `recovering` is true from a near stall until
 * the aircraft is level again, or until the pilot pulls with enough speed for it. `lifted` is true from
 * a climb over land that the pilot did not ask for until the aircraft is level again.
 */
export function assist(
  airframe: Airframe,
  asked: Demand,
  controls: Controls,
  sensors: Sensors,
  { altitude, ground, rise, detour }: Surroundings,
  { recovering, lifted }: { recovering: boolean; lifted: boolean },
): { demand: Demand; recovering: boolean; lifted: boolean } {
  const demand = { ...asked };
  const { pull } = envelope(airframe, sensors);
  const { climb, reserve } = sensors;
  const speed = Math.max(sensors.speed, 25);
  const bank = Math.atan2(-sensors.right, sensors.up);

  const least = SLOW.nose + SLOW.climbing * Math.max(Math.sin(climb), 0);
  const enough = clamp(reserve - least, 0, 1);
  let rescue = recovering && controls.pitch <= 0;
  if (enough === 0) rescue = true;
  else if (enough > 0.8 && Math.abs(climb) < 0.03 && Math.abs(bank) < 0.1) rescue = false;

  // The path takes a moment to bend, so steering for it has to be gentle.
  const towards = (angle: number, pace: number) => ((angle - climb) * speed * pace) / GRAVITY;
  const banked = Math.abs(bank) > NEARLY_LEVEL.bank;
  if (controls.roll === 0 && (!banked || (rescue && enough > 0))) {
    demand.roll -= clamp(bank * 2, -1.5, 1.5);
  }
  if (controls.pitch === 0 && !banked && Math.abs(climb) < NEARLY_LEVEL.climb) {
    demand.load += clamp(towards(0, 0.8), -0.5, 0.5);
  }
  if (rescue) {
    // Over the top and down for speed, then gently back to level.
    const over = sensors.up > 0 ? 0.3 - 1.3 * Math.max(Math.sin(climb), 0) : 1.5;
    const level = Math.cos(climb) + clamp(towards(0, 0.8), -1, 0.4 * pull);
    const load = over * (1 - enough) + level * enough;
    demand.load = controls.pitch < 0 ? Math.min(demand.load, load) : load;
  }

  // The steepest dive that a pull-up at a comfortable load still ends in time.
  const comfortable = Math.max(Math.min(airframe.limits.pull * 0.6, pull * 0.8), 1.2);
  const radius = (speed * speed) / ((comfortable - 1) * GRAVITY);
  // Lift that points down bends the path down before the aircraft can be turned over.
  const bending = ((sensors.load * sensors.lift - Math.cos(climb)) * GRAVITY) / speed;
  const soon = climb + Math.min(bending, 0) * REACTION;
  const sinking = Math.max(-Math.sin(soon) * speed, 0);
  // Skimming leaves room for turns, but lift has to point up to end a dive.
  const leeway = 0.8 * clamp(1 - sinking / 25, 0.2, 1);
  const tipped = clamp((Math.abs(bank) - leeway) / 0.4, 0, 1);
  const turning = 0.3 + Math.max(Math.abs(bank) - leeway, 0) / (airframe.limits.roll * 0.7);
  const room = altitude - ground - SKIM - sinking * turning;
  const flare = (-room * FLARE) / speed;
  const pullUp = room > 0 ? -Math.acos(Math.max(1 - room / radius, -1)) : flare;
  // A pilot who is steering means to go around the land, as long as there is a way.
  const ahead = controls.roll !== 0 || banked ? detour : rise;
  const land = ahead > -2 ? Math.atan(ahead) : -Math.PI;
  const steepest = Math.max(pullUp, flare, land);
  const danger = clamp(1 - (soon - steepest) / 0.12, 0, 1);
  const handsOff = controls.pitch === 0 && !banked;
  const forLand = danger > 0 && steepest === land && land > 0;
  const lift = handsOff && (forLand || (lifted && climb > 0.01));
  if (lift && !rescue) demand.load += clamp(towards(Math.max(land, 0), 0.8), -0.5, 0);
  if (danger > 0) {
    const bend = Math.min((sinking * FLARE) / GRAVITY, comfortable - 1);
    const tilt = Math.max(sensors.up, 0.3);
    const needed = (Math.cos(climb) + bend + towards(steepest, 2)) / tilt;
    demand.load = Math.max(
      demand.load,
      Math.max(demand.load, 0) * (1 - danger) + Math.min(needed, pull) * danger,
    );
    // Straight down, any direction is up.
    const righting = danger * tipped * clamp(Math.cos(climb) * 2, 0, 1);
    demand.load *= 1 - righting * (1 - clamp(sensors.up * 2, 0, 1));
    const upright = clamp(-bank * 4, -airframe.limits.roll, airframe.limits.roll);
    demand.roll = demand.roll * (1 - righting) + upright * righting;
    demand.slip *= 1 - danger;
  }
  return { demand, recovering: rescue, lifted: lift };
}
