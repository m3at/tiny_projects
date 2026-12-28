import { describe, expect, test } from 'vitest';
import { AIRFRAMES } from './airframe.ts';
import { type Controls, GRAVITY } from './control.ts';
import { type Aircraft, createAircraft, instruments, stepFlight, successor } from './flight.ts';
import { heightAt, learnSlope, type Plane } from './hull.ts';

/** Waves as [length in metres, direction in radians, share of the height]. */
const WAVES = [
  [74, 0.3, 0.75],
  [43, 1.1, 0.5],
  [27, -0.6, 0.35],
  [16, 2, 0.2],
] as const;

/** A swell with a standard deviation of `height` metres, whose waves travel as they do in deep water. */
function swell(height: number, x: number, z: number, time: number): Plane {
  const plane: Plane = { x, z, height: 0, slope: [0, 0] };
  for (const [length, direction, share] of WAVES) {
    const k = (2 * Math.PI) / length;
    const [kx, kz] = [k * Math.cos(direction), k * Math.sin(direction)];
    const phase = kx * x + kz * z - Math.sqrt(GRAVITY * k) * time;
    const size = 1.42 * share * height;
    plane.height += size * Math.sin(phase);
    plane.slope[0] += size * kx * Math.cos(phase);
    plane.slope[1] += size * kz * Math.cos(phase);
  }
  return plane;
}
/** It rises towards the north, from two metres under water. */
const beach: Plane = { x: 0, z: -60, height: 0, slope: [0, -0.06] };
/** Standard deviations of the sea in calm, clear, broken and stormy weather. */
const SEAS = [0, 0.25, 0.5, 0.7];
const degrees = Math.PI / 180;

describe.each(['seaplane', 'scooper'] as const)('%s', (name) => {
  const airframe = AIRFRAMES[name];
  const { hull } = airframe;
  if (!hull) throw new Error('It cannot float');
  const rest = -hull.waterline;

  /** A flight with memory: controls stay as they are, and the sea is measured three frames late. */
  function flight(
    height: number,
    speed: number,
    { assist = true, sea = 0, tank = 0, updraught = 0, land = undefined as Plane | undefined } = {},
  ) {
    const craft = createAircraft([0, height, 0], 0, { speed, power: 0 });
    craft.tank = tank;
    const measured: Plane[] = [];
    let frame = 0;
    const seen = { load: [9, -9], impact: 0, bank: 0, hit: craft.hit, recovering: false };
    const fly = (input: Partial<Controls>, seconds: number, each?: (craft: Aircraft) => void) => {
      const controls = { pitch: 0, roll: 0, yaw: 0, throttle: 0, brake: 0, ...input };
      for (let i = 0; i < seconds * 60; i++) {
        const [x, , z] = craft.position;
        measured.push(swell(sea, x, z, frame++ / 60));
        const ground = land ? heightAt(land, craft.position) : -90;
        stepFlight(craft, airframe, { afterburner: false, drop: false, ...controls }, 1 / 60, {
          assist,
          turbulence: 0,
          updraught,
          ground: Math.max(ground, 0),
          rise: -100,
          detour: -100,
          sea: measured[Math.max(measured.length - 4, 0)],
          land: ground > -4 ? land : undefined,
        });
        seen.load = [
          Math.min(seen.load[0] ?? 0, craft.load),
          Math.max(seen.load[1] ?? 0, craft.load),
        ];
        seen.impact = Math.max(seen.impact, craft.impact);
        seen.bank = Math.max(seen.bank, Math.abs(instruments(craft).bank));
        seen.hit ??= craft.hit;
        seen.recovering ||= craft.recovering || craft.stalled;
        each?.(craft);
      }
      return { ...instruments(craft), ...seen };
    };
    return { craft, fly };
  }

  test.each([true, false])('floats level at its waterline', (assist) => {
    const { craft, fly } = flight(rest + 0.4, 0, { assist });
    const { altitude, pitch, bank } = fly({}, 20);
    expect(altitude).toBeCloseTo(rest, 1);
    expect(craft.immersion).toBeCloseTo(1, 1);
    expect(craft.load).toBeCloseTo(1, 1);
    expect(Math.abs(pitch)).toBeLessThan(1.5 * degrees);
    // A narrow hull may lean on one of its floats.
    expect(Math.abs(bank)).toBeLessThan(4 * degrees);
  });

  test.each(SEAS)('rides a swell of %d m without drifting off or tipping over', (sea) => {
    const { craft, fly } = flight(rest, 0, { sea });
    let apart = 0;
    fly({}, 60, ({ position, sea }) => {
      apart = Math.max(apart, Math.abs(position[1] - (sea?.height ?? 0) - rest));
    });
    expect(apart).toBeLessThan(0.15 + sea);
    const { bank, hit, load } = fly({}, 0);
    expect(hit).toBeUndefined();
    expect(bank).toBeLessThan(20 * degrees);
    expect(load[1]).toBeLessThan(2);
    expect(Math.hypot(craft.position[0], craft.position[2])).toBeLessThan(40);
  });

  test.each(SEAS)('lands by itself with the engine idling, over a swell of %d m', (sea) => {
    const { craft, fly } = flight(40, 0.95 * hull.landing, { sea });
    const landed = fly({}, 60);
    expect(landed.hit).toBeUndefined();
    if (sea < 0.7) expect(landed.recovering).toBe(false);
    expect(landed.impact).toBeLessThan(1.5 + 6 * sea);
    expect(landed.bank).toBeLessThan((8 + 25 * sea) * degrees);
    expect(landed.load[1]).toBeLessThan(1.6 + 4 * sea);
    expect(craft.settled).toBe(1);
    expect(landed.speed).toBeLessThan(12);
  });

  test('a full pull holds it off the water only for a while when the engine idles', () => {
    const { craft, fly } = flight(5, hull.landing);
    fly({ pitch: 0.95 }, 35);
    expect(craft.settled).toBe(1);
  });

  test('an idling engine close to the water ends a turn and lands soon', () => {
    const { craft, fly } = flight(15, 1.6 * hull.landing);
    fly({ roll: 0.5, throttle: 0.5 }, 0.8);
    fly({}, 25);
    expect(craft.settled).toBe(1);
  });

  test.each(SEAS)('lands while the stick is held forward, from cruise, over %d m', (sea) => {
    const { speed, power } = airframe.cruise;
    const { craft, fly } = flight(150, speed, { sea });
    const landed = fly({ pitch: -0.95, throttle: power }, 30);
    expect(landed.hit).toBeUndefined();
    expect(landed.impact).toBeLessThan(1 + 8 * sea);
    // It goes on planing on what power there is, and may skip over waves.
    expect(craft.position[1]).toBeLessThan(1.5 * rest + 3 * sea + 0.5);
    expect(landed.speed).toBeGreaterThan(25);
    expect(landed.speed).toBeLessThan(1.05 * hull.landing);
  });

  test.each([-0.1, -0.95])('comes down smoothly with the stick at %d', (pitch) => {
    const { craft, fly } = flight(12, 1.2 * hull.landing);
    while (craft.settled === 0) fly({ pitch, throttle: airframe.cruise.power }, 0.1);
    const { load, impact } = fly({}, 0);
    expect(load[1]).toBeLessThan(1.4);
    expect(impact).toBeLessThan(1);
  });

  test('survives a push that comes late and slowly', () => {
    const landed = flight(12, 0.55 * hull.landing, { sea: 0.4 }).fly(
      { pitch: -0.95, throttle: 0.3 },
      15,
    );
    expect(landed.hit).toBeUndefined();
    expect(landed.impact).toBeLessThan(6);
  });

  test('skims above the water with the stick held forward and a lot of power', () => {
    const { craft, fly } = flight(60, airframe.cruise.speed, { tank: 1 });
    expect(fly({ pitch: -0.95, throttle: 0.95 }, 30).altitude).toBeGreaterThan(8);
    expect(craft.settled).toBe(0);
  });

  test('stays on the water while the stick is held forward, whatever the power', () => {
    const { craft, fly } = flight(rest, 0);
    const { speed } = fly({ throttle: 1, pitch: -0.95 }, 30);
    expect(craft.settled).toBe(1);
    expect(speed).toBeGreaterThan(25);
    expect(speed).toBeLessThan(hull.landing);
  });

  test('ignores waves that were measured far away', () => {
    const { craft, fly } = flight(rest, 0, { sea: 0.25 });
    for (const jump of [5000, -5000]) {
      fly({}, 1);
      craft.position[0] += jump;
      expect(fly({}, 0.1).hit).toBeUndefined();
      expect(Math.abs(craft.sea?.height ?? 0)).toBeLessThan(1);
    }
  });

  test('planes steadily without a hand on the stick', () => {
    const { craft, fly } = flight(rest, 0);
    fly({ throttle: 0.6 }, 8);
    const throttle = name === 'scooper' ? 0.6 : 0.22;
    fly({ throttle }, 12);
    const [heights, pitches] = [[] as number[], [] as number[]];
    fly({ throttle }, 5, (now) => {
      heights.push(now.position[1]);
      pitches.push(instruments(now).pitch);
      expect(now.immersion).toBeLessThan(0.6);
    });
    expect(craft.settled).toBe(1);
    expect(Math.max(...heights) - Math.min(...heights)).toBeLessThan(0.15);
    expect(Math.max(...pitches) - Math.min(...pitches)).toBeLessThan(2 * degrees);
  });

  test.each(SEAS)('takes off under full power with the stick pulled, from %d m', (sea) => {
    const { craft, fly } = flight(rest, 0, { sea });
    let seconds = 0;
    while (craft.position[1] < 5 && seconds < 40) {
      fly({ throttle: 1, pitch: 0.95 }, 0.5);
      seconds += 0.5;
    }
    expect(seconds).toBeLessThan(name === 'scooper' ? 16 : 7);
    const away = fly({ throttle: 1, pitch: 0.4 }, 5);
    expect(away.altitude).toBeGreaterThan(10);
    expect(away.hit).toBeUndefined();
    expect(away.recovering).toBe(false);
    expect(away.bank).toBeLessThan(25 * degrees);
  });

  test('takes off by itself once it is fast', () => {
    const { craft, fly } = flight(rest, 0);
    const { altitude, climb, recovering } = fly({ throttle: 1 }, name === 'scooper' ? 60 : 25);
    expect(craft.settled).toBe(0);
    expect(altitude).toBeGreaterThan(8);
    expect(altitude).toBeLessThan(40);
    expect(Math.abs(climb)).toBeLessThan(1);
    expect(recovering).toBe(false);
  });

  test('without assist, it lands and takes off by hand', () => {
    const { craft, fly } = flight(8, hull.landing, { assist: false });
    // A steady hand holds a gentle descent.
    const hold = (throttle: number, climb: number, seconds: number) => {
      for (let i = 0; i < seconds * 10; i++) {
        const { speed, climb: now, pitch } = instruments(craft);
        const wanted = Math.min(0.03 + (climb - now) / speed, 0.15);
        fly({ throttle, pitch: Math.min(Math.max((wanted - pitch) * 2, -0.3), 0.6) }, 0.1);
      }
    };
    hold(0.1, -0.8, 40);
    const landed = fly({}, 0);
    expect(landed.hit).toBeUndefined();
    expect(craft.settled).toBeGreaterThan(0);
    hold(1, 6, 30);
    expect(instruments(craft).altitude).toBeGreaterThan(10);
    expect(fly({}, 0).hit).toBeUndefined();
  });

  test('without assist, it settles after a rough touchdown, and full power does not bury the nose', () => {
    const { craft, fly } = flight(rest + 1, hull.landing, { assist: false, sea: 0.3 });
    craft.velocity[1] = -5;
    expect(fly({}, 40).hit).toBeUndefined();
    expect(craft.settled).toBe(1);
    fly({ throttle: 1 }, 15);
    expect(fly({}, 0).hit).toBeUndefined();
  });

  test('turns on the water without tipping, slowly and on the step', () => {
    for (const throttle of [0.1, 0.5]) {
      const { craft, fly } = flight(rest, 0);
      fly({ throttle }, 5);
      const { heading } = instruments(craft);
      const turned = fly({ throttle, roll: 1 }, 3);
      expect(
        turned.heading - heading + (turned.heading < heading ? 2 * Math.PI : 0),
      ).toBeGreaterThan(0.15);
      expect(fly({ throttle, roll: 1, yaw: 1 }, 6).bank).toBeLessThan(12 * degrees);
      expect(craft.hit).toBeUndefined();
      expect(craft.settled).toBe(1);
    }
  });

  test('stops and backs off with the propellers reversed', () => {
    const { craft, fly } = flight(rest, 12);
    fly({ brake: 1 }, 15);
    expect(craft.velocity[2]).toBeGreaterThan(0.5);
    expect(craft.velocity[2]).toBeLessThan(4);
  });

  test('stays on the water below rising air', () => {
    const { fly } = flight(rest, 0, { updraught: 10 });
    const { hit, impact, altitude } = fly({}, 5);
    expect(hit).toBeUndefined();
    expect(impact).toBeLessThan(1);
    expect(altitude).toBeLessThan(rest + 0.5);
  });

  test.each([undefined, beach])('takes the place of the other one that floats', (land) => {
    const other = AIRFRAMES[name === 'seaplane' ? 'scooper' : 'seaplane'];
    const before = createAircraft([0, -(other.hull?.waterline ?? 0), 0], 0, {
      speed: 10,
      power: 0,
    });
    const settle = { afterburner: false, drop: false, pitch: 0, roll: 0, yaw: 0, brake: 0 };
    const conditions = {
      assist: true,
      turbulence: 0,
      updraught: 0,
      rise: -100,
      detour: -100,
      land,
    };
    for (let i = 0; i < 1500; i++) {
      const ground = land ? Math.max(heightAt(land, before.position), 0) : 0;
      const throttle = i < 1200 ? 0.2 : 0;
      stepFlight(before, other, { ...settle, throttle }, 1 / 60, {
        ...conditions,
        ground,
        sea: swell(0, 0, 0, 0),
      });
    }
    const { craft, fly } = flight(0, 0, { land });
    Object.assign(craft, successor(before, other, airframe));
    const after = fly({}, 5);
    expect(after.hit).toBeUndefined();
    expect(after.speed).toBeLessThan(1.5);
    expect(craft.settled).toBe(1);
  });

  test.each([
    ['at', 10, 0.2],
    ['up', 30, 0],
  ])('comes to rest %s a beach, and leaves it again', (_, speed, throttle) => {
    const land = beach;
    const { craft, fly } = flight(rest, speed, { land });
    fly({ throttle }, 25);
    const ashore = fly({}, 10);
    expect(ashore.hit).toBeUndefined();
    expect(ashore.speed).toBeLessThan(1);
    expect(ashore.bank).toBeLessThan(10 * degrees);
    const [, , ashoreAt] = craft.position;
    fly({ brake: 1 }, 40);
    expect(craft.position[2]).toBeGreaterThan(ashoreAt + 5);
    expect(craft.position[1]).toBeCloseTo(rest, 0);
  });

  test.each([
    ['falls into the sea', 0, -25, 0],
    ['dives into it', -60, -30, 0],
    ['cartwheels over a wing', 0, -4, 60],
  ])('is lost when it %s', (_, pitch, climb, bank) => {
    const { craft, fly } = flight(name === 'scooper' ? 14 : 7, 40, { assist: false });
    craft.attitude = [
      Math.sin((pitch * degrees) / 2),
      0,
      -Math.sin((bank * degrees) / 2),
      Math.cos((bank * degrees) / 2) * Math.cos((pitch * degrees) / 2),
    ];
    craft.velocity[1] = climb;
    expect(fly({}, 2).hit).toBe('water');
  });

  test('stays whole in numbers whatever hits the water', () => {
    for (let i = 0; i < 60; i++) {
      const angle = (k: number) => Math.sin(i * k);
      const { craft, fly } = flight(3 + 3 * angle(5.1), 120 * Math.abs(angle(2.3)), {
        assist: i % 2 === 0,
        sea: 0.7,
      });
      const [x, y, z] = [angle(1.7), angle(2.9), angle(3.7)];
      const size = Math.hypot(x, y, z, 0.4);
      craft.attitude = [x / size, y / size, z / size, 0.4 / size];
      craft.velocity = [40 * angle(7.7), -60 * Math.abs(angle(4.4)), 40 * angle(6.1)];
      fly({ throttle: 1, pitch: angle(8), roll: angle(9) }, 4, ({ position, velocity }) => {
        expect(position.every(Number.isFinite)).toBe(true);
        expect(Math.hypot(...velocity)).toBeLessThan(150);
      });
    }
  });

  if (!airframe.tank) return;

  test('fills its tanks on the step within a dozen seconds, and full power copes', () => {
    const { craft, fly } = flight(rest + 1, 38);
    fly({ throttle: 1 }, 2);
    let seconds = 0;
    while (craft.tank < 1 && seconds < 30) {
      fly({ throttle: 1 }, 0.1);
      seconds += 0.1;
    }
    expect(seconds).toBeGreaterThan(6);
    expect(seconds).toBeLessThan(12);
    fly({ throttle: 1 }, 2);
    expect(craft.probes).toBe(0);
    const before = instruments(craft).speed;
    expect(fly({ throttle: 1 }, 5).speed).toBeGreaterThan(before + 2);
    fly({ throttle: 1, pitch: 0.95 }, 10);
    expect(instruments(craft).altitude).toBeGreaterThan(15);
  });

  test.each([true, false])(
    'climbs well with full tanks, and goes on without a hand on the stick',
    (assist) => {
      for (const seconds of [4, 8]) {
        const { fly } = flight(rest, 50, { tank: 1, assist });
        fly({ throttle: 1 }, 1);
        fly({ throttle: 1, pitch: assist ? 0.95 : 0.4 }, seconds);
        const before = fly({ throttle: 1 }, 1);
        const after = fly({ throttle: 1 }, 10);
        expect(after.altitude).toBeGreaterThan(before.altitude + 40);
        // Without assist, the trim goes gently over the top of a climb that is too steep to last.
        expect(after.climb).toBeGreaterThan(assist ? 0.8 * before.climb : -10);
        expect(after.recovering).toBe(false);
        expect(after.hit).toBeUndefined();
      }
    },
  );

  test.each(SEAS)(
    'goes on filling its tanks when the stick is let go, over a swell of %d m',
    (sea) => {
      const { craft, fly } = flight(40, 60, { sea });
      while (craft.probes < 1) fly({ throttle: 0.5, pitch: -0.95 }, 0.1);
      fly({ throttle: 0.5 }, 25);
      expect(craft.tank).toBeGreaterThan(0.9);
    },
  );

  test('goes down for water whatever the power, and fills up', () => {
    const { craft, fly } = flight(60, airframe.cruise.speed);
    expect(fly({ pitch: -0.95, throttle: 1 }, 30).hit).toBeUndefined();
    expect(craft.tank).toBe(1);
  });

  test('leaves the tanks alone while it lands with the engines idling, and in flight', () => {
    const { craft, fly } = flight(5, 50);
    fly({}, 30);
    expect(craft.settled).toBe(1);
    expect(craft.tank).toBe(0);
  });

  test('drops a full load in two and a half seconds, and leaps up', () => {
    const { craft, fly } = flight(200, 95, { tank: 1 });
    fly({ throttle: 0.6 }, 3);
    const { altitude } = instruments(craft);
    fly({ throttle: 0.6, drop: true }, 0.7);
    fly({ throttle: 0.6 }, 1);
    expect(craft.doors).toBe(0);
    expect(craft.tank).toBeGreaterThan(0.5);
    expect(craft.tank).toBeLessThan(0.8);
    const left = craft.tank;
    fly({ throttle: 0.6, drop: true }, 0.2 + 2.3 * left);
    expect(craft.tank).toBe(0);
    expect(craft.flow).toBe(0);
    const after = fly({ throttle: 0.6 }, 8);
    expect(after.altitude).toBeGreaterThan(altitude + 8);
    // From level flight, the leap ends by itself.
    expect(Math.abs(after.climb)).toBeLessThan(1);
  });

  test('is slower to pick up speed and to roll with full tanks', () => {
    const [empty, full] = [0, 1].map((tank) => {
      const { craft, fly } = flight(500, 60, { tank });
      fly({ throttle: 1, roll: 1 }, 0.4);
      const rate = -craft.rates[2];
      return { rate, speed: fly({ throttle: 1 }, 6).speed };
    });
    expect(full?.speed).toBeLessThan((empty?.speed ?? 0) - 3);
    expect(full?.rate).toBeLessThan(empty?.rate ?? 0);
  });
});

test('the slope of the land follows from the heights along the way', () => {
  const beach: Plane = { x: 5, z: 8, height: 1, slope: [0.1, -0.05] };
  let known: Plane | undefined;
  for (let i = 0; i < 80; i++) {
    const [x, z] = [i * 0.5, 10 * Math.sin(i / 8)];
    known = learnSlope(known, x, z, heightAt(beach, [x, 0, z]));
  }
  expect(known?.slope[0]).toBeCloseTo(0.1, 1);
  expect(known?.slope[1]).toBeCloseTo(-0.05, 1);
});
