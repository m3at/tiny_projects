import { expect, test } from 'vitest';
import type { Controls } from '../sim/control.ts';
import { Throttle } from './throttle.ts';

function lever(hasAfterburner = true) {
  const controls: Controls = {
    pitch: 0,
    roll: 0,
    yaw: 0,
    throttle: 0.5,
    afterburner: false,
    brake: 0,
    drop: false,
  };
  const throttle = new Throttle();
  let doubles = 0;
  const press = (faster: boolean, slower: boolean, seconds: number, flying = true) => {
    for (let i = 0; i < Math.round(seconds * 60); i++) {
      const twice = throttle.update(
        controls,
        { faster, slower },
        { flying, hasAfterburner },
        1 / 60,
      );
      if (twice) doubles++;
    }
  };
  const hold = (change: number, seconds: number) => press(change > 0, change < 0, seconds);
  const doubleTap = () => {
    for (const change of [1, 0, 1, 0]) hold(change, 0.08);
  };
  return { controls, press, hold, doubleTap, doubles: () => doubles };
}

test('holding reaches full power, never the afterburner', () => {
  const { controls, hold } = lever();
  hold(1, 5);
  expect(controls).toMatchObject({ throttle: 1, afterburner: false });
  // Presses with a pause in between are not a double tap.
  hold(0, 0.5);
  hold(1, 0.1);
  hold(0, 0.5);
  hold(1, 0.1);
  expect(controls.afterburner).toBe(false);
});

test('a double tap lights the afterburner at full power, and another puts it out', () => {
  const { controls, doubleTap } = lever();
  doubleTap();
  expect(controls).toMatchObject({ throttle: 1, afterburner: true });
  doubleTap();
  expect(controls).toMatchObject({ throttle: 1, afterburner: false });
});

test('slower puts the afterburner out and goes on to reduce power', () => {
  const { controls, hold, doubleTap } = lever();
  doubleTap();
  hold(-1, 0.5);
  expect(controls.afterburner).toBe(false);
  expect(controls.throttle).toBeCloseTo(0.75, 1);
  hold(-1, 2);
  expect(controls).toMatchObject({ throttle: 0, brake: 1 });
});

test('without an afterburner a double tap is only reported', () => {
  const { controls, hold, doubleTap, doubles } = lever(false);
  hold(1, 0.1);
  hold(0, 0.5);
  expect(doubles()).toBe(0);
  doubleTap();
  expect(doubles()).toBe(1);
  expect(controls.afterburner).toBe(false);
  expect(controls.throttle).toBeLessThan(0.7);
});

test('slower wins over faster, and never counts towards a double tap', () => {
  const { controls, press, hold, doubleTap } = lever();
  doubleTap();
  press(true, false, 0.1);
  press(true, true, 0.1);
  expect(controls.afterburner).toBe(false);
  hold(0, 1);
  // Held throughout, with a tap on "slower" in between.
  press(true, false, 0.1);
  press(true, true, 0.1);
  press(true, false, 0.1);
  expect(controls.afterburner).toBe(false);
});

test('a pause between two presses keeps them apart', () => {
  const { controls, press, hold } = lever();
  hold(1, 0.05);
  press(false, false, 10, false);
  hold(1, 0.05);
  expect(controls.afterburner).toBe(false);
});
