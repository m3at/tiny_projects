import { clamp, lerp, ramp } from '../math.ts';
import { settling } from './afloat.ts';
import type { Airframe } from './airframe.ts';
import { type Controls, type Demand, envelope, GRAVITY, type Sensors } from './control.ts';
import type { Aircraft } from './flight.ts';

/** Where the aircraft is over the land. */
export type Surroundings = {
  altitude: number;
  /** Height of the surface below, in metres. */
  ground: number;
  /** Slope of the climb that clears the land along the present path, a turn included. */
  rise: number;
  /** The same for the easiest of all turns, at the last moment for a hard pull-up. */
  detour: number;
  /** Which side of the land ahead is lower, from -1 for the left to 1 for the right. */
  lower?: number;
  /** Height of the sea below an aircraft that can land on it. */
  sea?: number;
};

/** Bank and climb, in radians, below which letting go of the stick levels the aircraft: less climb for a heavy one. */
const NEARLY_LEVEL = { bank: 0.35, climb: 0.1 };
/** Bank in radians of a turn around land that is too steep to climb over, which has to be nearly level. */
const AROUND = 0.34;
/** Height above the surface that dives end at, in metres. */
const SKIM = 11;
/** How gently dives flare out: the share of the height that is lost per second. */
const FLARE = 1.3;
/** Seconds that it takes to change where the lift points. */
const REACTION = 0.4;
/**
 * Load factor in reach at which the engine helps, just above the water, in flight and after a near stall, and
 * at which the nose goes down: sooner in a climb.
 */
const SLOW = { arriving: 2.4, engine: 1.8, recovering: 2.6, nose: 1.3, climbing: 1.5 };

/** Throttle and height of the keel in metres below which holding the nose down means landing. */
export const PRESSING = { power: 0.9, height: 25 };
/** Whether that much power means skimming above the water instead. With room in the tanks, it never does. */
export const skims = ({ tank }: Airframe, craft: Pick<Aircraft, 'tank'>, throttle: number) =>
  throttle >= PRESSING.power && !(tank > 0 && craft.tank < 1);
/** Height in metres of a hull above the water below which getting slow means landing, and above which it does not. */
const APPROACH = { within: 12, beyond: 150 };
/** How a hull comes down when the engine idles: m/s at the water, and more per metre above it, up to a limit. */
const DESCENT = { least: 0.7, perMetre: 0.3, most: 11 };
/**
 * Climbs that keep an aircraft from running out of speed, in radians: when it is just fast enough to fly, and
 * what a lot of speed adds to the climb that the engine can keep up.
 */
const LEAVING = { slow: 0.04, fast: 1.2 };
/** How fast it climbs away from the water by itself, in m/s. */
const DEPARTURE = 4;
/** The steepest dive of a flying boat in radians, which does not turn over. */
const STEEPEST_DIVE = -1.4;
/** The fastest way down to the water that a push may ask for: m/s when it gets there, and more per metre above. */
const PUSH = { least: 1.4, perMetre: 0.7 };
/** Throttle below which the engine counts as idling. */
const IDLE = 0.15;

/** Height of the keel above the water, without end where it cannot land. */
const clearance = ({ hull }: Airframe, { altitude, sea }: Surroundings) =>
  hull && sea !== undefined ? altitude + hull.keel - sea : Number.POSITIVE_INFINITY;

/** Any bank is fine, also halfway through a roll. */
const FREE = Number.POSITIVE_INFINITY;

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
  if (!hull) return FREE;
  const room = Math.max(above - sinking / response, 0);
  const reach = (room + 0.7 * (wing.height - hull.keel)) / (wing.span / 2);
  const clearing = reach < 1 ? Math.asin(reach) : FREE;
  const holding =
    room < 80
      ? lerp(
          Math.acos(clamp((1.25 + sinking / 8) / Math.min(reserve, 0.75 * limits.pull))),
          Math.PI,
          ramp(30, 80, room),
        )
      : FREE;
  const returning = 0.5 + 0.35 * limits.roll * Math.sqrt((2 * room * response) / GRAVITY);
  return Math.min(clearing, holding, returning < Math.PI ? returning : FREE);
}

/** Engine power that keeps the aircraft from getting too slow. */
export function rescuePower(
  airframe: Airframe,
  { reserve, right }: Sensors,
  around: Surroundings,
  recovering: boolean,
) {
  const above = clearance(airframe, around);
  const high = ramp(APPROACH.within, APPROACH.beyond, above);
  const enough = lerp(SLOW.arriving, recovering ? SLOW.recovering : SLOW.engine, high);
  // A turn takes more lift than flying straight.
  const spare = reserve * Math.sqrt(Math.max(1 - right * right, 0.25));
  return ramp(enough, SLOW.nose, spare) * ramp(0, 6, above);
}

/**
 * Leaves the flying to the stick, apart from three things: almost level becomes level, a stall is
 * flown out of, and dives end just above the surface. `recovering` is true from a near stall until
 * the aircraft is level again, or until a pilot who steers has the speed for it. `lifted` is true from
 * a climb that the pilot did not ask for, over land or rid of a load, until the aircraft is level again.
 * `slowing` is how much of the airbrake it uses.
 */
export function assist(
  airframe: Airframe,
  asked: Demand,
  controls: Controls,
  sensors: Sensors,
  around: Surroundings,
  {
    recovering,
    lifted,
    settled,
    flow,
    probes,
    tank,
    power,
  }: Pick<Aircraft, 'recovering' | 'lifted' | 'settled' | 'flow' | 'probes' | 'tank' | 'power'>,
): { demand: Demand; recovering: boolean; lifted: boolean; slowing: number } {
  const { altitude, ground, rise, detour, lower = 0 } = around;
  const demand = { ...asked };
  const { pull } = envelope(airframe, sensors);
  const { climb, reserve } = sensors;
  const { response } = airframe;
  const speed = Math.max(sensors.speed, 25);
  const bank = Math.atan2(-sensors.right, sensors.up);

  const least = SLOW.nose + SLOW.climbing * Math.max(Math.sin(climb), 0);
  const above = clearance(airframe, around);
  const enough = above < APPROACH.within ? 1 : clamp(reserve - least, 0, 1);
  const steering = controls.pitch !== 0 || controls.roll !== 0;
  const recovered = steering
    ? reserve > SLOW.recovering
    : Math.abs(climb) < 0.03 && Math.abs(bank) < 0.1;
  const rescue =
    enough === 0 || (recovering && controls.pitch <= 0 && !(enough > 0.8 && recovered));

  // The path takes a moment to bend, so steering for it has to be gentle.
  const towards = (angle: number, pace: number) => ((angle - climb) * speed * pace) / GRAVITY;
  const idle = controls.throttle < IDLE && above < APPROACH.beyond;
  /** From 0 to 1 where an idling engine means that the water comes next, whatever the speed. */
  const arriving = idle ? ramp(4 * PRESSING.height, PRESSING.height, above) : 0;
  const banked = arriving < 1 && Math.abs(bank) > NEARLY_LEVEL.bank;
  if (controls.roll === 0 && (!banked || (rescue && enough > 0))) {
    // Where even full power does not take it over the land, a gentle turn leads around it.
    const beyond = lifted ? ramp(0, 0.1, rise - sensors.excess) * ramp(0.8, 0.95, power) : 0;
    demand.roll -= clamp((bank - lower * beyond * AROUND) * 2, -1.5, 1.5);
  }
  // Holding the nose down close to the water asks for a landing as well, unless there is a lot of power.
  const pressing =
    (!skims(airframe, { tank }, controls.throttle) || settled > 0) && above < PRESSING.height
      ? ramp(0, 0.15, -controls.pitch) * (1 - settling(airframe, speed * 1.35))
      : 0;
  const levelling = climb > -NEARLY_LEVEL.climb && climb < NEARLY_LEVEL.climb * Math.sqrt(response);
  // While the tanks fill, a wave that throws the hull up does not end that.
  const landing = Math.max(settling(airframe, speed) * (idle ? 1 : probes), arriving);
  if (controls.pitch === 0 && (landing > 0 || levelling)) {
    const sink = Math.min(DESCENT.least + DESCENT.perMetre * Math.max(above, 0), DESCENT.most);
    // Turns stay level as well.
    demand.load +=
      clamp(towards((-sink * landing) / speed, 0.8), -0.5, 0.5) / Math.max(sensors.up, 0.3);
  }
  // An engine that has to do more than it was asked for may keep the aircraft up, but not climbing.
  const missing = rescuePower(airframe, sensors, around, recovering) - controls.throttle;
  if (controls.pitch === 0) demand.load += clamp(missing * 10) * clamp(towards(0, 0.8), -0.5, 0);
  // Over the top and down for speed, then gently back to level.
  const over = sensors.up > 0 ? 0.3 - 1.3 * Math.max(Math.sin(climb), 0) : 1.5;
  if (controls.pitch > 0) {
    // Whoever keeps pulling gets less and less of it, down to what just keeps the speed.
    demand.load = Math.min(demand.load, lerp(over, demand.load, clamp(enough * 2)));
  } else if (rescue) {
    const level =
      (Math.cos(climb) + clamp(towards(0, 0.8), -1, 0.4 * pull)) / Math.max(sensors.up, 0.5);
    const load = over * (1 - enough) + level * enough;
    demand.load = controls.pitch < 0 ? Math.min(demand.load, load) : load;
  }

  const sinking = Math.max(-Math.sin(climb) * speed, 0);
  if (above < Number.POSITIVE_INFINITY) {
    const tilt = steepestBank(airframe, reserve, above, sinking);
    demand.roll = clamp(demand.roll, (-tilt - bank) * 3, (tilt - bank) * 3);
    // Speed comes before height after leaving the water, and always for a heavy aircraft. With the engine
    // idling, a pull only holds it off the water for a while.
    const steady = Math.min(sensors.excess, (reserve - 0.3 - SLOW.nose) / SLOW.climbing);
    const slowly = idle ? -DESCENT.least / speed : Math.max(steady, LEAVING.slow);
    const steepest = slowly + LEAVING.fast * response * ramp(SLOW.recovering, 7, reserve);
    const spare = response < 1 ? 1 : 1 - ramp(APPROACH.beyond / 2, APPROACH.beyond, above);
    // Only what lifts it up counts, so a turn may be as tight as the wings allow.
    const most = (Math.cos(climb) + towards(steepest, 1.2)) / Math.max(sensors.lift, 0.1);
    demand.load = lerp(demand.load, Math.min(demand.load, Math.max(most, 0.5)), spare);
    // The closer to the water, the gentler a push, or a heavy aircraft would not get its nose up again.
    const down = -(PUSH.least + PUSH.perMetre * Math.max(above, 0)) / speed;
    const steep = sensors.up > 0 ? Math.max(down, STEEPEST_DIVE) : down;
    demand.load = Math.max(demand.load, Math.cos(climb) + towards(steep, 1.2));
  }

  // The steepest dive that a pull-up at a comfortable load still ends in time, though it costs speed.
  const comfortable = Math.max(pull * 0.6, 1.2);
  const late = 1 / response;
  const radius = (speed * speed) / ((comfortable - 1) * GRAVITY);
  // Lift that points down bends the path down before the aircraft can be turned over.
  const bending = ((sensors.steady * sensors.lift - Math.cos(climb)) * GRAVITY) / speed;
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
  const rate = -room * FLARE - PUSH.least * low;
  // A flying boat that has become fast enough to fly leaves the water gently.
  const flare = (above < APPROACH.within ? Math.min(rate, DEPARTURE) : rate) / speed;
  const pullUp = room > 0 ? -Math.acos(Math.max(1 - room / radius, -1)) : flare;
  // A pilot who is steering means to go around the land, as long as there is a way. Let go, a turn goes on as it is.
  const ahead = controls.roll !== 0 || (banked && controls.pitch !== 0) ? detour : rise;
  const land = ahead > -2 ? Math.atan(ahead) : -Math.PI;
  const steepest = Math.max(pullUp, flare, land);
  const danger = clamp(1 - (soon - steepest) / 0.12, 0, 1);
  const handsOff = controls.pitch === 0 && (!banked || controls.roll === 0);
  const forLand = danger > 0 && steepest === land && land > 0;
  const leaping = flow < 0;
  const lift = handsOff && (forLand || (leaping && levelling) || (lifted && climb > 0.01));
  if (lift && !rescue && !leaping) {
    // At high speed it takes more to level out before the climb has gone on for a kilometre.
    demand.load += clamp(
      towards(Math.max(land, 0), 0.8),
      -Math.max(0.5, (ramp(-0.1, -0.6, rise) * speed) / 200),
      0,
    );
  }
  if (danger > 0) {
    const bend = Math.min((falling * FLARE) / GRAVITY, comfortable - 1);
    const tilt = Math.max(sensors.up, 0.3);
    const needed = (Math.cos(climb) + bend + towards(steepest, lerp(1.6, 1.2, low))) / tilt;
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
