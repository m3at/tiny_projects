import { clamp, lerp, ramp } from '../math.ts';
import { settling } from './afloat.ts';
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
  /** Height of the sea below an aircraft that can land on it. */
  sea?: number;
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

/** Throttle and height of the keel in metres below which holding the nose down means landing. */
export const PRESSING = { power: 0.9, height: 25 };
/** Height in metres of a hull above the water below which getting slow means landing, and above which it does not. */
const APPROACH = { within: 12, beyond: 150 };
/** How a hull comes down when the engine idles: m/s at the water, and more per metre above it, up to a limit. */
const DESCENT = { least: 0.7, perMetre: 0.3, most: 8 };
/** Steepest climbs close to the water in radians, just fast enough to fly and with speed to spare. */
const LEAVING = { slow: 0.04, fast: 1.2 };
/** How fast it climbs away from the water by itself, in m/s. */
const DEPARTURE = 4;
/** The least load factor in g that a push may ask for at the water, and how much less per metre above it. */
const PUSH = { least: 0.5, perMetre: 0.05 };
/** Throttle below which the engine counts as idling. */
const IDLE = 0.15;

/** Height of the keel above the water, without end where it cannot land. */
const clearance = ({ hull }: Airframe, { altitude, sea }: Surroundings) =>
  hull && sea !== undefined ? altitude + hull.keel - sea : Number.POSITIVE_INFINITY;

/** How far a wingtip reaches below the keel in a bank, in metres. */
const wingtipDepth = ({ hull, wing }: Airframe, bank: number) =>
  hull
    ? Math.max((Math.abs(Math.sin(bank)) * wing.span) / 2 - 0.7 * (wing.height - hull.keel), 0)
    : 0;

/**
 * The bank at which the wings clear the water and still hold the aircraft up, and which leaves the time
 * to roll back while it falls.
 */
function steepestBank(
  { hull, wing, limits, response }: Airframe,
  reserve: number,
  above: number,
  sinking: number,
) {
  if (!hull) return Math.PI;
  const room = Math.max(above - sinking / response, 0);
  const reach = (room + 0.7 * (wing.height - hull.keel)) / (wing.span / 2);
  const clearing = reach < 1 ? Math.asin(reach) : Math.PI;
  const holding = lerp(
    Math.acos(clamp((1.25 + sinking / 8) / reserve)),
    Math.PI,
    ramp(30, 200, room),
  );
  const returning = 0.5 + 0.35 * limits.roll * Math.sqrt((2 * room) / GRAVITY);
  return Math.min(clearing, holding, returning < Math.PI ? returning : Number.POSITIVE_INFINITY);
}

/** Engine power that keeps the aircraft from getting too slow. */
export const rescuePower = (airframe: Airframe, { reserve }: Sensors, around: Surroundings) =>
  clamp((SLOW.engine - reserve) / (SLOW.engine - SLOW.nose), 0, 1) *
  ramp(APPROACH.within, APPROACH.beyond, clearance(airframe, around));

/**
 * Leaves the flying to the stick, apart from three things: almost level becomes level, a stall is
 * flown out of, and dives end just above the surface. `recovering` is true from a near stall until
 * the aircraft is level again, or until the pilot pulls with enough speed for it. `lifted` is true from
 * a climb over land that the pilot did not ask for until the aircraft is level again. `slowing` is how
 * much of the airbrake it uses.
 */
export function assist(
  airframe: Airframe,
  asked: Demand,
  controls: Controls,
  sensors: Sensors,
  around: Surroundings,
  { recovering, lifted, settled }: { recovering: boolean; lifted: boolean; settled: number },
): { demand: Demand; recovering: boolean; lifted: boolean; slowing: number } {
  const { altitude, ground, rise, detour } = around;
  const demand = { ...asked };
  const { pull } = envelope(airframe, sensors);
  const { climb, reserve } = sensors;
  const { response } = airframe;
  const speed = Math.max(sensors.speed, 25);
  const bank = Math.atan2(-sensors.right, sensors.up);

  const least = SLOW.nose + SLOW.climbing * Math.max(Math.sin(climb), 0);
  const above = clearance(airframe, around);
  const enough = above < APPROACH.within ? 1 : clamp(reserve - least, 0, 1);
  let rescue = recovering && controls.pitch <= 0;
  if (enough === 0) rescue = true;
  else if (enough > 0.8 && Math.abs(climb) < 0.03 && Math.abs(bank) < 0.1) rescue = false;

  // The path takes a moment to bend, so steering for it has to be gentle.
  const towards = (angle: number, pace: number) => ((angle - climb) * speed * pace) / GRAVITY;
  const idle = controls.throttle < IDLE && above < APPROACH.beyond;
  /** From 0 to 1 where an idling engine means that the water comes next, whatever the speed. */
  const arriving = idle ? ramp(4 * PRESSING.height, PRESSING.height, above) : 0;
  const banked = arriving < 1 && Math.abs(bank) > NEARLY_LEVEL.bank;
  if (controls.roll === 0 && (!banked || (rescue && enough > 0))) {
    demand.roll -= clamp(bank * 2, -1.5, 1.5);
  }
  // Holding the nose down close to the water asks for a landing as well, unless there is a lot of power.
  const pressing =
    (controls.throttle < PRESSING.power || settled > 0) &&
    above < PRESSING.height &&
    controls.pitch < -0.3
      ? 1 - settling(airframe, speed * 1.35)
      : 0;
  const landing = idle ? Math.max(settling(airframe, speed), arriving) : 0;
  if (controls.pitch === 0 && !banked && (landing > 0 || Math.abs(climb) < NEARLY_LEVEL.climb)) {
    const sink = Math.min(DESCENT.least + DESCENT.perMetre * Math.max(above, 0), DESCENT.most);
    demand.load += clamp(towards((-sink * landing) / speed, 0.8), -0.5, 0.5);
  }
  if (rescue) {
    // Over the top and down for speed, then gently back to level.
    const over = sensors.up > 0 ? 0.3 - 1.3 * Math.max(Math.sin(climb), 0) : 1.5;
    const level = Math.cos(climb) + clamp(towards(0, 0.8), -1, 0.4 * pull);
    const load = over * (1 - enough) + level * enough;
    demand.load = controls.pitch < 0 ? Math.min(demand.load, load) : load;
  }

  const sinking = Math.max(-Math.sin(climb) * speed, 0);
  if (above < Number.POSITIVE_INFINITY) {
    const tilt = steepestBank(airframe, reserve, above, sinking);
    demand.roll = clamp(demand.roll, (-tilt - bank) * 3, (tilt - bank) * 3);
    demand.slip *= ramp(1, 2, reserve);
    // Speed comes before height after leaving the water, and always for a heavy aircraft.
    const steepest = lerp(LEAVING.slow, LEAVING.fast * response, ramp(1.5, 7, reserve));
    const spare = lerp(1, 1 - ramp(APPROACH.beyond / 2, APPROACH.beyond, above), response);
    const most = Math.cos(climb) + towards(steepest, 1.2);
    demand.load = lerp(demand.load, Math.min(demand.load, Math.max(most, 0.5)), spare);
    // The closer to the water, the gentler a push, or a heavy aircraft would not get its nose up again.
    demand.load = Math.max(demand.load, PUSH.least - PUSH.perMetre * response * above);
  }

  // The steepest dive that a pull-up at a comfortable load still ends in time.
  const comfortable = Math.max(Math.min(airframe.limits.pull * 0.6, pull * 0.8), 1.2);
  const late = 1 / response;
  const radius = (late * speed * speed) / ((comfortable - 1) * GRAVITY);
  // Lift that points down bends the path down before the aircraft can be turned over.
  const bending = ((sensors.load * sensors.lift - Math.cos(climb)) * GRAVITY) / speed;
  const soon = climb + Math.min(bending, 0) * REACTION;
  const falling = Math.max(-Math.sin(soon) * speed, 0);
  // Skimming leaves room for turns, but lift has to point up to end a dive.
  const leeway = 0.8 * clamp(1 - falling / 25, 0.2, 1);
  const tipped = clamp((Math.abs(bank) - leeway) / 0.4, 0, 1);
  const turning = 0.3 + Math.max(Math.abs(bank) - leeway, 0) / (airframe.limits.roll * 0.7);
  // Slowly enough, a hull may go all the way down to the water.
  const low = above < Number.POSITIVE_INFINITY ? settling(airframe, speed) : 0;
  const floor =
    low > 0
      ? lerp(ground + SKIM, altitude - above + wingtipDepth(airframe, bank), low)
      : ground + SKIM;
  const room = altitude - floor - falling * turning * late;
  const rate = -room * FLARE - DESCENT.least * low;
  // A flying boat that has become fast enough to fly leaves the water gently.
  const flare = (above < APPROACH.within ? Math.min(rate, DEPARTURE) : rate) / speed;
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
    const bend = Math.min((falling * FLARE) / GRAVITY, comfortable - 1);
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
  // Coming in, it helps to lose the speed that a landing does not need, and all of it on the water.
  const slowing = Math.max(
    settled > 0 ? arriving * ramp(4, 12, sensors.speed) : landing * ramp(1.6, 3, reserve),
    pressing,
  );
  return { demand, recovering: rescue, lifted: lift, slowing };
}
