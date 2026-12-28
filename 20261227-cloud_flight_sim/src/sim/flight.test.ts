import { describe, expect, test } from 'vitest';
import * as quat from '../linear/quat.ts';
import * as vec3 from '../linear/vec3.ts';
import { clamp } from '../math.ts';
import { type Airflow, airloads, type Deflections } from './aerodynamics.ts';
import { AIRFRAMES } from './airframe.ts';
import { cessna } from './cessna.ts';
import { type Controls, GRAVITY } from './control.ts';
import {
  type Aircraft,
  bodyAxes,
  type Conditions,
  createAircraft,
  instruments,
  stepFlight,
  successor,
} from './flight.ts';
import type { Plane } from './hull.ts';

const manual: Conditions = {
  assist: false,
  turbulence: 0,
  updraught: 0,
  ground: -90,
  rise: -100,
  detour: -100,
};
const assisted: Conditions = { ...manual, assist: true };
const calm = { x: 0, z: 0, height: 0, slope: [0, 0] } satisfies Plane;
const overSea: Conditions = { ...assisted, ground: 0, sea: calm };

describe('a Cessna 172, against its published stability derivatives', () => {
  const [speed, density, chord] = [66.7, 1.055, 1.49];
  const { area, span } = cessna.wing;
  const pressure = 0.5 * density * speed * speed * area;
  const at = (alpha: number, beta: number, rates: Airflow['rates'], controls?: Deflections) => {
    const { force, moment } = airloads(
      cessna,
      {
        velocity: [speed * Math.sin(beta), -speed * Math.sin(alpha), -speed * Math.cos(alpha)],
        rates,
        density,
        slipstream: 0,
        flaps: 0,
      },
      controls ?? { pitch: 0, roll: 0, yaw: 0 },
    );
    return {
      lift: (force[1] * Math.cos(alpha) + force[2] * Math.sin(alpha)) / pressure,
      pitching: moment[0] / pressure / chord,
      yawing: -moment[1] / pressure / span,
      rolling: -moment[2] / pressure / span,
    };
  };
  const [e, rate] = [1e-3, 0.01];
  const still = at(0, 0, [0, 0, 0]);
  const [climbing, slipping] = [at(e, 0, [0, 0, 0]), at(0, e, [0, 0, 0])];
  const [pitching, yawing] = [at(0, 0, [rate, 0, 0]), at(0, 0, [0, -rate, 0])];
  const rolling = at(0, 0, [0, 0, -rate]);

  test.each([
    ['lift over angle of attack', (climbing.lift - still.lift) / e, 4.6],
    ['pitch stability', (climbing.pitching - still.pitching) / e, -0.89],
    // Published apart for the rotation and for the lag of the downwash, which this model leaves out.
    [
      'pitch damping',
      (pitching.pitching - still.pitching) / ((rate * chord) / 2 / speed),
      -12.4 - 5.2,
    ],
    ['roll from sideslip', (slipping.rolling - still.rolling) / e, -0.089],
    ['yaw stability', (slipping.yawing - still.yawing) / e, 0.065],
    ['yaw damping', (yawing.yawing - still.yawing) / ((rate * span) / 2 / speed), -0.099],
    ['roll damping', (rolling.rolling - still.rolling) / ((rate * span) / 2 / speed), -0.47],
  ])('%s', (_, model, published) => {
    expect(model / published).toBeGreaterThan(0.65);
    expect(model / published).toBeLessThan(1.5);
  });
});

describe.each(Object.entries(AIRFRAMES))('%s', (name, airframe) => {
  const cruise = (altitude = 1500) => createAircraft([0, altitude, 0], 0, airframe.cruise);
  const neutral: Controls = {
    pitch: 0,
    roll: 0,
    yaw: 0,
    throttle: airframe.cruise.power,
    afterburner: false,
    brake: 0,
    drop: false,
  };

  /** The lowest that assist lets its centre come above the sea. */
  const least = airframe.hull ? -airframe.hull.waterline : 4;
  const { response } = airframe;

  function fly(craft: Aircraft, input: Partial<Controls>, seconds: number, conditions = manual) {
    let lowest = craft.position[1];
    let hit: Aircraft['hit'];
    for (let t = 0; t < seconds - 1e-9; t += 1 / 60) {
      stepFlight(craft, airframe, { ...neutral, ...input }, 1 / 60, conditions);
      lowest = Math.min(lowest, craft.position[1]);
      hit ??= craft.hit;
    }
    const state = instruments(craft);
    return { ...state, lowest, hit, slope: Math.asin(state.climb / state.speed) };
  }
  const degrees = Math.PI / 180;

  test.each([manual, assisted])('hands off, it holds height, heading and speed', (conditions) => {
    const state = fly(cruise(), {}, 60, conditions);
    expect(Math.abs(state.altitude - 1500)).toBeLessThan(120);
    expect(Math.abs(state.bank)).toBeLessThan(0.01);
    expect(Math.cos(state.heading)).toBeGreaterThan(0.999);
    expect(Math.abs(state.speed / airframe.cruise.speed - 1)).toBeLessThan(0.08);
  });

  test.each([manual, assisted])('answers the stick within a fraction of a second', (conditions) => {
    const { limits } = airframe;
    const [pull, roll, rudder] = [cruise(), cruise(), cruise()];
    // Flying boats are held to what their wings can do.
    const bend = ((limits.pull - 1) * GRAVITY) / airframe.cruise.speed;
    const [pitching, rolling] = airframe.hull
      ? [0.75 * bend, 0.8 * limits.roll]
      : [35 * degrees, 150 * degrees];
    fly(pull, { pitch: 0.95 }, 0.15 / response, conditions);
    expect(pull.rates[0]).toBeGreaterThan(pitching);
    fly(roll, { roll: 1 }, 0.2 / response, conditions);
    expect(-roll.rates[2]).toBeGreaterThan(rolling);
    fly(rudder, { yaw: 1 }, 0.2 / response, conditions);
    expect(-rudder.rates[1]).toBeGreaterThan(25 * response * degrees);
  });

  test('assist stops a roll or a pull when the stick is let go', () => {
    const craft = cruise();
    fly(craft, { roll: 1 }, 0.4, assisted);
    fly(craft, {}, 0.25 / response ** 2, assisted);
    expect(Math.abs(craft.rates[2])).toBeLessThan(5 * degrees);
    fly(craft, { pitch: 1 }, 0.5, assisted);
    fly(craft, {}, 0.5 / response, assisted);
    expect(Math.abs(craft.rates[0])).toBeLessThan(10 * degrees);
  });

  test('assist levels out what is nearly level, and leaves the rest alone', () => {
    const near = cruise();
    fly(near, { roll: 0.5 }, 0.12 / response ** 2, assisted);
    expect(instruments(near).bank).toBeGreaterThan(3 * degrees);
    expect(Math.abs(fly(near, {}, 4, assisted).bank)).toBeLessThan(0.5 * degrees);

    const banked = cruise();
    const before = fly(banked, { roll: 1 }, 0.25 / response ** 2, assisted);
    const { bank } = fly(banked, {}, 0.5 / response, assisted);
    expect(bank).toBeGreaterThan(before.bank);
    const after = fly(banked, {}, 6, assisted);
    expect(after.bank).toBeCloseTo(bank, 1);
    expect(after.heading).toBeGreaterThan(0.2);
    expect(Math.abs(after.altitude - 1500)).toBeLessThan(60);
  });

  test('a turn goes on for a minute with the stick let go', () => {
    const turn = (conditions: Conditions) => {
      const craft = cruise();
      while (instruments(craft).bank < 0.7) fly(craft, { roll: 0.5 }, 1 / 60, conditions);
      const before = fly(craft, {}, 3, conditions);
      const after = fly(craft, {}, 60, conditions);
      return { rolled: after.bank - before.bank, climbed: after.altitude - before.altitude };
    };
    const helped = turn(assisted);
    expect(Math.abs(helped.rolled)).toBeLessThan(2 * degrees);
    expect(Math.abs(helped.climbed)).toBeLessThan(15);
    // Without it, the wings may level by themselves, but it must not end in a spiral dive.
    const alone = turn(manual);
    expect(alone.rolled).toBeLessThan(1 * degrees);
    expect(alone.climbed).toBeGreaterThan(-300);
  });

  test('assist keeps a climb', () => {
    const craft = cruise(3000);
    const { slope } = fly(craft, { pitch: 0.5, throttle: 1 }, 1.5, assisted);
    const settled = fly(craft, { throttle: 1 }, 1, assisted).slope;
    expect(settled).toBeGreaterThan(slope * 0.9);
    expect(fly(craft, { throttle: 1 }, 5, assisted).slope).toBeCloseTo(settled, 1);
  });

  test.each([-0.2, 0.2])('assist keeps the bank of a turn along a slope of %d', (slope) => {
    const craft = cruise(3000);
    const { speed } = airframe.cruise;
    craft.attitude = quat.fromAttitude(0, slope, -0.8);
    craft.velocity = vec3.scale(bodyAxes(craft.attitude).forward, speed);
    const { bank } = fly(craft, { throttle: slope > 0 ? 1 : 0.2 }, 15, assisted);
    expect(bank).toBeGreaterThan(0.75);
    expect(bank).toBeLessThan(0.85);
  });

  test('assist ends a climb that takes more power than the pilot asks for', () => {
    const craft = cruise();
    fly(craft, { pitch: 0.4, throttle: 0 }, 1, assisted);
    fly(craft, { throttle: 0 }, 50, assisted);
    expect(Math.abs(fly(craft, { throttle: 0 }, 5, assisted).climb)).toBeLessThan(0.5);
  });

  test('turns over and over for as long as the stick is held', () => {
    const craft = cruise(4000);
    let [inverted, turned] = [false, 0];
    let before = bodyAxes(craft.attitude).forward;
    for (let i = 0; i < 60 * 25; i++) {
      fly(craft, { pitch: 0.95, throttle: 1 }, 1 / 60, assisted);
      const { forward, up } = bodyAxes(craft.attitude);
      turned += vec3.angle(before, forward);
      before = forward;
      inverted ||= up[1] < -0.9;
    }
    // A heavy aircraft runs out of speed on the way up, and assist brings it back down.
    expect(inverted).toBe(airframe.limits.pull > 4);
    expect(turned).toBeGreaterThan(inverted ? 3 * Math.PI : 2);
  });

  test('a held roll goes all the way round above the sea', () => {
    const craft = cruise();
    let slowest = 9;
    fly(craft, { roll: 1 }, 1.5, overSea);
    for (let i = 0; i < 60 * 8; i++) {
      fly(craft, { roll: 1 }, 1 / 60, overSea);
      slowest = Math.min(slowest, -craft.rates[2]);
    }
    expect(slowest).toBeGreaterThan(0.8 * airframe.limits.roll);
  });

  test('assist gives in to a stick held back as far as the speed lasts, without nodding', () => {
    const craft = cruise(3000);
    fly(craft, { pitch: 0.5, throttle: 0 }, 60, assisted);
    let [least, most] = [9, -9];
    for (let i = 0; i < 60 * 5; i++) {
      fly(craft, { pitch: 0.5, throttle: 0 }, 1 / 60, assisted);
      [least, most] = [Math.min(least, craft.load), Math.max(most, craft.load)];
    }
    expect(most - least).toBeLessThan(0.2);
  });

  test('assist never stalls, however it is pulled about', () => {
    const craft = cruise(4000);
    let stalled = 0;
    for (let i = 0; i < 60 * 60; i++) {
      const roll = Math.sign(Math.sin(i / 70));
      const input = { roll: i % 400 < 60 ? roll : 0, yaw: i % 900 < 200 ? 1 : 0, throttle: 0 };
      fly(craft, { pitch: 1, ...input }, 1 / 60, assisted);
      if (craft.stalled) stalled++;
    }
    expect(stalled).toBe(0);
  });

  test('assist recovers from running out of speed in a climb', () => {
    const craft = cruise(3000);
    while (instruments(craft).pitch < 1.2 && !craft.recovering) {
      fly(craft, { pitch: 1 }, 1 / 60, assisted);
    }
    const state = fly(craft, { throttle: 0 }, 60, assisted);
    expect(Math.abs(state.slope)).toBeLessThan(0.1);
    expect(Math.abs(state.bank)).toBeLessThan(0.1);
    expect(craft.recovering).toBe(false);
  });

  test('assist gives the wings back to a pilot who steers with speed to spare', () => {
    const craft = cruise(3000);
    craft.velocity = vec3.scale(bodyAxes(craft.attitude).forward, 15);
    fly(craft, {}, 1 / 60, assisted);
    expect(craft.recovering).toBe(true);
    for (let i = 0; i < 600; i++) {
      const roll = clamp((0.6 - instruments(craft).bank) * 2, -0.5, 0.5) || 0.01;
      fly(craft, { roll, throttle: 1 }, 1 / 60, assisted);
    }
    expect(craft.recovering).toBe(false);
  });

  test.each([
    ['straight down', -90, 0],
    ['straight up', 90, 0],
    ['steeply down, inverted', -80, 180],
    ['steeply up, inverted', 80, 180],
    ['level, inverted', 0, 180],
    ['on its side', 0, 90],
  ])('assist can take over pointing %s, and never hits the sea', (_, pitch, bank) => {
    for (const speed of [30, airframe.cruise.speed]) {
      const craft = cruise(2500);
      craft.attitude = quat.multiply(
        quat.fromAxisAngle([1, 0, 0], pitch * degrees),
        quat.fromAxisAngle([0, 0, 1], -bank * degrees),
      );
      craft.velocity = vec3.scale(bodyAxes(craft.attitude).forward, speed);
      const { lowest, hit } = fly(craft, {}, 60, overSea);
      expect(hit).toBeUndefined();
      expect(lowest).toBeGreaterThan(airframe.hull ? least : 5);
    }
  });

  test.each([
    [500, 0, 0],
    [1500, 0, 1],
    [900, 0.4, 0],
    [600, -1, 1],
  ])(
    'a dive from %d m ends in skimming the sea (roll %d, throttle %d)',
    (height, roll, throttle) => {
      const craft = cruise(height);
      let lowest = height;
      for (let i = 0; i < 40; i++) {
        // Rolls one way and back now and then, as a player would.
        const side = i % 16 === 1 ? roll : i % 16 === 9 ? -roll : 0;
        const input = { pitch: i % 8 < 5 ? -0.6 : 0, roll: side, throttle };
        const state = fly(craft, input, 0.5, overSea);
        expect(state.hit).toBeUndefined();
        lowest = Math.min(lowest, state.lowest);
      }
      expect(lowest).toBeGreaterThan(least);
      const skimming = fly(craft, { pitch: -1 }, 25, overSea);
      expect(skimming.lowest).toBeGreaterThan(least);
      expect(skimming.altitude).toBeLessThan(30);
      // Holding the stick down there must not make it bounce.
      let [lightest, heaviest] = [9, -9];
      for (let i = 0; i < 180; i++) {
        fly(craft, { pitch: -1 }, 1 / 60, overSea);
        [lightest, heaviest] = [Math.min(lightest, craft.load), Math.max(heaviest, craft.load)];
      }
      expect(heaviest - lightest).toBeLessThan(0.5);
    },
  );

  test.each<[string, number, Partial<Controls>, number]>([
    ['a held roll', 400, { roll: 1 }, 30],
    ['a held roll and dive', 200, { roll: 1, pitch: -1 }, 30],
    ['a held roll and pull', 30, { roll: 1, pitch: 1 }, 30],
    ['held roll and rudder', 200, { roll: 1, yaw: 1 }, 30],
    ['a vertical dive', 1300, { pitch: -0.95 }, 5],
  ])('assist keeps %s out of the sea', (_, height, input, seconds) => {
    const craft = cruise(height);
    for (const state of [fly(craft, input, seconds, overSea), fly(craft, {}, 20, overSea)]) {
      expect(state.hit).toBeUndefined();
      expect(state.lowest).toBeGreaterThan(least);
    }
  });

  test('takes over the flight path of an aircraft that flies nose-high', () => {
    const slow = createAircraft([0, 900, 0], 0, { power: 0.3, speed: 50 });
    slow.attitude = quat.fromAttitude(0, 0.6, -0.5);
    slow.velocity[1] = -3;
    const next = successor(slow, AIRFRAMES.jet, airframe);
    const { climb, speed, heading, bank } = instruments(next);
    expect(climb).toBeLessThan(0);
    expect(climb).toBeGreaterThan(-5);
    expect(speed).toBeCloseTo(airframe.cruise.speed);
    expect(Math.cos(heading)).toBeGreaterThan(0.99);
    expect(bank).toBeCloseTo(0.5, 1);
  });

  test('without assist and hands off, it flies smoothly at any power', () => {
    for (const throttle of [0.3, 0.6, 1]) {
      const craft = cruise();
      fly(craft, { throttle }, 40);
      let [least, most] = [9, -9];
      for (let i = 0; i < 300; i++) {
        fly(craft, { throttle }, 1 / 60);
        [least, most] = [Math.min(least, craft.load), Math.max(most, craft.load)];
      }
      expect(most - least).toBeLessThan(0.1);
    }
  });

  test('rounding does no harm on its side', () => {
    const craft = cruise();
    craft.attitude = quat.normalize(
      quat.multiply(quat.fromAttitude(1e-4), quat.fromAxisAngle([0, 0, 1], -Math.PI / 2)),
    );
    expect(Math.abs(bodyAxes(craft.attitude).right[1])).toBeGreaterThan(1);
    expect(fly(craft, {}, 1, assisted).altitude).toBeGreaterThan(1000);
  });

  test('assist climbs over land that rises ahead', () => {
    // A ridge with flanks of 35 degrees, seen the way probe.wgsl sees it.
    const top = airframe.hull ? 500 : 900;
    const height = (z: number) => Math.max(top - Math.abs(z + 5000) * 0.7, 0);
    const craft = cruise(60);
    let [clearance, slowest] = [1e9, 1e9];
    while (craft.position[2] > -9000) {
      const [, y, z] = craft.position;
      let rise = -100;
      for (let i = 1; i <= 24; i++) {
        const ahead = (craft.velocity[2] * 7 * i) / 24;
        const land = height(z + ahead);
        if (land > 0) rise = Math.max(rise, (land + 45 - y) / Math.max(Math.abs(ahead), 1));
      }
      const { speed } = fly(craft, {}, 1 / 60, { ...assisted, ground: height(z), rise });
      slowest = Math.min(slowest, speed);
      clearance = Math.min(clearance, craft.position[1] - height(craft.position[2]));
    }
    expect(clearance).toBeGreaterThan(5);
    // The engine does a part of the work.
    expect(slowest).toBeGreaterThan(airframe.cruise.speed * 0.55);
    // It did not ask the pilot for the climb, so it ends it as well.
    expect(fly(craft, {}, 15, assisted).climb).toBeCloseTo(0, 0);
  });

  test('assist turns away from land that is too steep to climb over, unless the pilot steers', () => {
    const bankAt = (steepness: number, lower: number, controls = {}) => {
      const around = { ...assisted, rise: steepness, lower };
      return fly(cruise(), { throttle: 1, ...controls }, 5, around).bank;
    };
    expect(bankAt(1, 1)).toBeGreaterThan(0.2);
    expect(bankAt(1, -1)).toBeLessThan(-0.2);
    expect(bankAt(0.02, 1)).toBeCloseTo(0, 2);
    expect(bankAt(1, 1, { pitch: 0.1 })).toBeCloseTo(0, 2);
  });

  test('assist leaves a turn alone that leads around the land, as long as the pilot steers', () => {
    const turn = (detour: number, pitch = 0.4) => {
      const craft = cruise();
      while (instruments(craft).bank < 0.8) fly(craft, { roll: 1 }, 1 / 60, assisted);
      const { altitude } = instruments(craft);
      return (
        fly(craft, { pitch }, 1 / response, { ...assisted, rise: 1, detour }).altitude - altitude
      );
    };
    expect(turn(-100)).toBeCloseTo(turn(-99), 3);
    expect(turn(-100, 0)).toBeGreaterThan(turn(-100) + (airframe.hull ? 3 : 10));
    expect(turn(1)).toBeGreaterThan(turn(-100) + (airframe.hull ? 3 : 10));
  });

  test('throttle and brake set the speed', () => {
    const { speed } = airframe.cruise;
    expect(fly(cruise(), { throttle: 1 }, 30).speed).toBeGreaterThan(speed * 1.15);
    const coasting = fly(cruise(), { throttle: 0 }, 8).speed;
    expect(coasting).toBeLessThan(speed);
    expect(fly(cruise(), { throttle: 0, brake: 1 }, 8).speed).toBeLessThan(coasting * 0.9);
  });

  test('loses its speed within seconds once the engine idles, and keeps its height', () => {
    const { speed, altitude } = fly(cruise(), { throttle: 0 }, 10, assisted);
    expect(speed).toBeLessThan(0.65 * airframe.cruise.speed);
    expect(altitude).toBeGreaterThan(1480);
  });

  test('clouds shake the aircraft but do not throw it off course', () => {
    const craft = cruise();
    let [least, most] = [9, -9];
    for (let i = 0; i < 1200; i++) {
      stepFlight(craft, airframe, neutral, 1 / 60, { ...assisted, turbulence: 1 });
      [least, most] = [Math.min(least, craft.load), Math.max(most, craft.load)];
      expect(Math.abs(instruments(craft).bank)).toBeLessThan(0.4);
    }
    expect(most - least).toBeGreaterThan(0.3);
    expect(most - least).toBeLessThan(6);
    expect(Math.abs(craft.position[1] - 1500)).toBeLessThan(150);
  });

  test('rising air takes the aircraft along with assist', () => {
    const { climb, bank } = fly(cruise(), {}, 10, { ...assisted, updraught: 24 });
    expect(climb).toBeCloseTo(24, 0);
    expect(bank).toBeCloseTo(0, 1);
  });

  test('rising air gives height or speed without assist', () => {
    const energy = (updraught: number) => {
      const { altitude, speed } = fly(cruise(), {}, 20, { ...manual, updraught });
      return altitude + speed ** 2 / (2 * 9.81);
    };
    expect(energy(24)).toBeGreaterThan(energy(0) + 200);
  });

  test('assist keeps control in the walls of a great storm', () => {
    const craft = cruise();
    for (let i = 0; i < 1800; i++) {
      const updraught = 24 * Math.sin(i / 180);
      stepFlight(craft, airframe, neutral, 1 / 60, { ...assisted, turbulence: 2, updraught });
      expect(Math.abs(instruments(craft).bank)).toBeLessThan(0.7);
      expect(craft.stalled).toBe(false);
      expect(Math.abs(craft.load)).toBeLessThan(airframe.limits.pull);
    }
  });

  test('assist ends a dive above the sea in sinking air', () => {
    const craft = cruise(1200);
    let least = 1200;
    for (let i = 0; i < 900; i++) {
      const updraught = -9 * Math.min(craft.position[1] / 1500, 1);
      const input = { ...neutral, pitch: i < 200 ? -1 : 0 };
      stepFlight(craft, airframe, input, 1 / 60, { ...assisted, ground: 0, updraught });
      least = Math.min(least, craft.position[1]);
    }
    expect(least).toBeGreaterThan(3);
  });

  test.each([manual, assisted])('violent inputs never produce a broken state', (conditions) => {
    const craft = cruise();
    for (let i = 0; i < 3000; i++) {
      const axis = (k: number) => Math.sign(Math.sin(i * k));
      const input = {
        pitch: axis(0.07),
        roll: axis(0.05),
        yaw: axis(0.03),
        throttle: 1,
        afterburner: i % 90 < 45,
      };
      stepFlight(craft, airframe, { ...neutral, ...input }, 1 / 30, conditions);
      expect(craft.position.every(Number.isFinite)).toBe(true);
      expect(instruments(craft).speed).toBeLessThan(1200);
    }
  });

  if (name === 'jet') {
    test('a slow turn just above the sea is steady', () => {
      const craft = cruise(300);
      fly(craft, { roll: 0.6, throttle: 0 }, 40, overSea);
      let [least, most] = [9, -9];
      for (let i = 0; i < 300; i++) {
        fly(craft, { roll: 0.6, throttle: 0 }, 1 / 60, overSea);
        [least, most] = [Math.min(least, craft.load), Math.max(most, craft.load)];
      }
      expect(most - least).toBeLessThan(0.5);
    });

    test('the nose goes down nearly as willingly as up', () => {
      const [up, down] = [0.95, -0.95].map((pitch) => {
        const craft = cruise(3000);
        fly(craft, { pitch }, 0.3, assisted);
        return craft.rates[0] / degrees;
      });
      expect(up).toBeGreaterThan(70);
      expect(down).toBeLessThan(-40);
    });
  }

  // What only the trainer does.
  if (name !== 'propeller') return;

  test.each([70, 110, 155])(
    'without assist, the rudder is gentle and does not swing back at %i m/s',
    (speed) => {
      const craft = createAircraft([0, 1500, 0], 0, { ...airframe.cruise, speed });
      const slips = (input: Partial<Controls>, seconds: number) =>
        Array.from({ length: seconds * 60 }, () => {
          fly(craft, input, 1 / 60);
          const { right } = bodyAxes(craft.attitude);
          return (
            (Math.asin(vec3.dot(craft.velocity, right) / vec3.length(craft.velocity)) * 180) /
            Math.PI
          );
        });
      // The nose goes right, so the aircraft slips to its left.
      const pressed = slips({ yaw: 1 }, 1);
      expect(Math.min(...pressed)).toBeGreaterThan(-18);
      expect(Math.min(...pressed)).toBeLessThan(-6);
      expect(Math.max(...slips({}, 3))).toBeLessThan(3);
    },
  );

  test('without assist it stalls and spins, and recovers', () => {
    const craft = cruise(3000);
    fly(craft, { pitch: 1, throttle: 0 }, 4);
    let spinning = 0;
    for (let i = 0; i < 60 * 5; i++) {
      fly(craft, { pitch: 1, yaw: 1, throttle: 0 }, 1 / 60);
      if (craft.stalled && -craft.rates[1] > 1.5) spinning++;
    }
    expect(spinning).toBeGreaterThan(60 * 3);
    fly(craft, {}, 4);
    expect(craft.stalled).toBe(false);
    expect(Math.hypot(...craft.rates)).toBeLessThan(0.5);
  });
});
