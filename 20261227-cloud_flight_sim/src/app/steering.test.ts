import { describe, expect, test } from 'vitest';
import { AIRFRAMES } from '../sim/airframe.ts';
import type { Controls } from '../sim/control.ts';
import { bodyAxes, createAircraft, instruments, stepFlight } from '../sim/flight.ts';
import { steepest, steer, type Thumb } from './steering.ts';

const degrees = (angle: number) => (angle * 180) / Math.PI;

describe.each(Object.entries(AIRFRAMES))('a thumb flies the %s', (_, airframe) => {
  const begin = (height = 1500) => {
    const craft = createAircraft([0, height, 0], 0, airframe.cruise);
    let controls: Controls;
    const fly = (seconds: number, thumb: Partial<Thumb>, each = () => {}) => {
      for (let i = 0; i < seconds * 60; i++) {
        controls = {
          ...{ throttle: airframe.cruise.power, afterburner: false, brake: 0, drop: false },
          ...steer({ x: 0, y: 0, ...thumb }, craft, airframe),
        };
        stepFlight(craft, airframe, controls, 1 / 60, {
          ...{ assist: true, turbulence: 0, updraught: 0, ground: 0, rise: -100, detour: -100 },
          sea: { x: 0, z: 0, height: 0, slope: [0, 0] },
        });
        each();
      }
      return { ...instruments(craft), controls };
    };
    return { craft, fly };
  };

  test('it leans as far as the thumb does, without overshooting or sinking, and levels when let go', () => {
    const { fly, craft } = begin();
    let most = 0;
    const note = () => {
      most = Math.max(most, instruments(craft).bank);
    };
    const full = degrees(steepest(airframe));
    expect(degrees(fly(4, { x: 1 }, note).bank)).toBeCloseTo(full, -1);
    expect(degrees(most)).toBeLessThan(full + 4);
    const half = fly(3, { x: 0.6 });
    expect(degrees(half.bank)).toBeGreaterThan(0.2 * full);
    expect(degrees(half.bank)).toBeLessThan(0.6 * full);
    expect(half.altitude).toBeGreaterThan(1460);
    const level = fly(4, {});
    expect(Math.abs(degrees(level.bank))).toBeLessThan(1);
    // Assist takes a stick that is not used for nobody at the controls.
    expect(level.controls).toMatchObject({ roll: 0, pitch: 0, yaw: 0 });
  });

  test('a turn that is pulled is tight and stays at its height', () => {
    const { fly } = begin();
    const { altitude, bank } = fly(6, { x: 0.83, y: 0.83 });
    expect(degrees(bank)).toBeGreaterThan(degrees(steepest(airframe)));
    expect(degrees(bank)).toBeLessThan(100);
    expect(Math.abs(altitude - 1500)).toBeLessThan(400);
  });

  test.runIf(airframe.response === 1)('a loop stays in its plane, and ends upright', () => {
    const { fly, craft } = begin();
    let aside = 0;
    let turnedOver = false;
    // No thumb moves in a straight line.
    fly(4, { x: 0.12, y: 1 }, () => {
      aside = Math.max(aside, Math.abs(craft.velocity[0]));
      turnedOver ||= Math.abs(instruments(craft).bank) > 2;
    });
    expect(turnedOver).toBe(true);
    expect(aside).toBeLessThan(5);
    fly(5, {});
    const { right, up } = bodyAxes(craft.attitude);
    expect(Math.abs(right[1])).toBeLessThan(0.05);
    expect(up[1]).toBeGreaterThan(0);
  });

  test('on its back, it rolls the way the thumb points', () => {
    const { craft } = begin();
    for (const side of [-1, 1]) {
      for (const lean of [-0.2, 0.2]) {
        craft.attitude = [0, 0, Math.cos(lean), Math.sin(lean)];
        expect(steer({ x: side, y: 0 }, craft, airframe).roll * side).toBeGreaterThan(0.5);
      }
    }
  });

  test.runIf('hull' in airframe)('on the water, x turns the hull instead of the wings', () => {
    const { craft } = begin();
    craft.settled = 1;
    expect(steer({ x: 1, y: 0 }, craft, airframe)).toMatchObject({ roll: 0, yaw: 1 });
  });
});

test('the thumb means one axis at a time until it goes clearly elsewhere', () => {
  const airframe = AIRFRAMES.propeller;
  const craft = createAircraft([0, 500, 0], 0, airframe.cruise);
  expect(steer({ x: 1, y: 0.18 }, craft, airframe).pitch).toBe(0);
  expect(steer({ x: 0.18, y: 1 }, craft, airframe)).toMatchObject({ pitch: 1, roll: 0 });
  expect(steer({ x: 0, y: 0.18 }, craft, airframe).pitch).toBeGreaterThan(0);
});
