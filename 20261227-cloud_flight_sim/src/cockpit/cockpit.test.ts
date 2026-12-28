import { expect, test } from 'vitest';
import * as quat from '../linear/quat.ts';
import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import type { View } from '../render/renderer.ts';
import type { AircraftModel } from '../sim/airframe.ts';
import { bodyAxes, createAircraft } from '../sim/flight.ts';
import { drawCockpit } from './cockpit.ts';
import { MAX_STROKES, type Pen, STROKE_FLOATS } from './pen.ts';
import { read } from './readings.ts';
import { DIALS as SEAPLANE_DIALS } from './seaplane.ts';
import { DIALS } from './trainer.ts';

const situation = {
  assist: false,
  throttle: 0.5,
  ground: 0,
  aspect: 1.6,
  sun: [0, 1, 0] as Vec3,
  cloud: 0,
  flash: [0, 0, 0, 0] as const,
  flicker: true,
};

function fly(pitch: number, bank: number, altitude = 1500) {
  const craft = createAircraft([0, altitude, 0], 0.7, { speed: 200, power: 0.6 });
  craft.attitude = quat.multiply(
    quat.multiply(craft.attitude, quat.fromAxisAngle([1, 0, 0], pitch)),
    quat.fromAxisAngle([0, 0, 1], -bank),
  );
  craft.velocity = vec3.scale(bodyAxes(craft.attitude).forward, 200);
  const view: View = { position: craft.position, fov: 1.1, ...bodyAxes(craft.attitude) };
  return { craft, view };
}

test('the horizon of the display lies on that of the world, whatever the size of the glass', () => {
  const { craft, view } = fly(0.1, 0.5);
  for (const scale of [1, 0.7]) {
    const { rung, nose, path } = read(craft, view, situation, scale);
    expect(nose?.[0]).toBeCloseTo(0);
    expect(path?.[1]).toBeCloseTo(0);
    const [left, middle, right] = [rung(0, -0.2), rung(0, 0), rung(0, 0.2)];
    if (!left || !middle || !right) throw new Error('the horizon is out of view');
    // Banked to the right, it falls to the left, and with the nose up it is below the middle.
    expect(Math.atan2(right[1] - left[1], right[0] - left[0])).toBeCloseTo(0.5);
    expect(Math.hypot(...middle) * scale).toBeCloseTo(Math.tan(0.1) / Math.tan(0.55));
    expect(middle[1]).toBeLessThan(0);
  }
});

test('every attitude fits on the sheet and stays on the glass', () => {
  for (const [model, width, height] of [
    ['propeller', 0.8, 0.385],
    ['seaplane', 0.8, 0.385],
    // The first officer's instruments, and a compass above the panel.
    ['scooper', 1.5, 1.05],
    ['jet', 0.8, 0.62],
  ] as const) {
    for (let pitch = -1.57; pitch < 1.6; pitch += 0.157) {
      for (const bank of [-3, -1.5, 0, 0.6, 3.1]) {
        const { craft, view } = fly(pitch, bank, 80);
        const image = drawCockpit(model, craft, view, situation);
        if (!image) throw new Error('nothing drawn');
        const { count, strokes } = image.pen;
        expect(count).toBeLessThan(MAX_STROKES);
        let [x, y] = [0, 0];
        for (let i = 0; i < count * STROKE_FLOATS; i += STROKE_FLOATS) {
          x = Math.max(x, Math.abs(strokes[i] ?? 9), Math.abs(strokes[i + 2] ?? 9));
          y = Math.max(y, Math.abs(strokes[i + 1] ?? 9), Math.abs(strokes[i + 3] ?? 9));
        }
        expect(x).toBeLessThan(width);
        expect(y).toBeLessThan(height);
      }
    }
  }
});

test('it warns of the surface only when the pilot has to act', () => {
  const { craft, view } = fly(-0.5, 0, 200);
  expect(read(craft, view, situation, 1).pullUp).toBe(true);
  expect(read(craft, view, { ...situation, assist: true }, 1).pullUp).toBe(false);
  expect(read(craft, view, { ...situation, ground: -3000 }, 1).pullUp).toBe(false);
});

/** Both ends of every stroke. */
function ends({ count, strokes }: Pen) {
  return Array.from({ length: count }, (_, i) => [
    ...strokes.subarray(i * STROKE_FLOATS, i * STROKE_FLOATS + 4),
  ]);
}

test('the ball rolls to the side that the aircraft slips to', () => {
  const { craft, view } = fly(0, 0);
  const { right, forward } = bodyAxes(craft.attitude);
  /** The ball is the only dot below the middle of the panel. */
  const ball = (slip: number) => {
    craft.velocity = vec3.addScaled(vec3.scale(forward, 200), right, slip);
    const image = drawCockpit('propeller', craft, view, situation);
    const dots = image && ends(image.pen).filter(([ax, ay, bx, by]) => ax === bx && ay === by);
    return dots?.find(([x = 9, y = 9]) => y < -0.12 && Math.abs(x) < 0.1)?.[0];
  };
  expect(ball(20)).toBeGreaterThan(0.02);
  expect(ball(-20)).toBeLessThan(-0.02);
});

test('the bank pointers point to the ground in the fighter and to the sky in the trainer', () => {
  const touches = (model: AircraftModel, bank: number, [x, y]: readonly [number, number]) => {
    const { craft, view } = fly(0, bank);
    const image = drawCockpit(model, craft, view, situation);
    if (!image) throw new Error('nothing drawn');
    return ends(image.pen).some(
      ([ax = 9, ay = 9, bx = 9, by = 9]) =>
        Math.min(Math.hypot(ax - x, ay - y), Math.hypot(bx - x, by - y)) < 1e-3,
    );
  };
  const [sin, cos] = [Math.sin(0.6), Math.cos(0.6)];
  // Right wing down: the ground is to the lower right, and the sky to the upper left.
  const ground = [0.465 * sin, -0.465 * cos] as const;
  expect(touches('jet', 0.6, ground)).toBe(true);
  expect(touches('jet', 0, ground)).toBe(false);
  for (const [model, { at, radius }] of [
    ['propeller', DIALS.horizon],
    ['seaplane', SEAPLANE_DIALS.horizon],
  ] as const) {
    const sky = [at[0] - 0.87 * radius * sin, at[1] + 0.87 * radius * cos] as const;
    expect(touches(model, 0.6, sky)).toBe(true);
    expect(touches(model, 0, sky)).toBe(false);
  }
});

test('the wing on the gauge of the seaplane tilts up with the angle of attack', () => {
  const nose = (alpha: number) => {
    const { craft, view } = fly(alpha, 0);
    const { right } = bodyAxes(craft.attitude);
    craft.velocity = vec3.scale(vec3.cross([0, 1, 0], right), 60);
    const pen = drawCockpit('seaplane', craft, view, situation)?.pen;
    if (!pen) throw new Error('nothing drawn');
    const [x, y] = SEAPLANE_DIALS.alpha.at;
    // Its leading edge is the highest end of a stroke that is close to the middle of the gauge.
    const near = ends(pen).filter(([, , bx = 9, by = 9]) => Math.hypot(bx - x, by - y) < 0.054);
    return Math.max(...near.map(([, , , by = 0]) => by));
  };
  expect(nose(0.2)).toBeGreaterThan(nose(0.1));
  expect(nose(0.1)).toBeGreaterThan(nose(-0.05));
});

test('a hull that rocks on the waves does not swing the angle of attack and the ball around', () => {
  const { craft, view } = fly(0, 0);
  const { right, up } = bodyAxes(craft.attitude);
  craft.velocity = vec3.addScaled(vec3.scale(up, -1.5), right, 1);
  const { alpha, slip } = read(craft, view, situation, 1);
  expect([Math.abs(alpha), Math.abs(slip)]).toEqual([0, 0]);
});

test('the plates of the water bomber light up while it scoops, drops, or is full', () => {
  const { craft, view } = fly(0, 0);
  /** From left to right: whether water comes in, goes out, and whether no more fits. */
  const lit = (state: Partial<typeof craft>) => {
    const image = drawCockpit('scooper', Object.assign(craft, state), view, situation);
    if (!image) throw new Error('nothing drawn');
    const { count, strokes } = image.pen;
    const bright: number[] = [];
    for (let i = 0; i < count * STROKE_FLOATS; i += STROKE_FLOATS) {
      if ((strokes[i + 6] ?? 0) > 1) bright.push(strokes[i] ?? 0);
    }
    return bright;
  };
  expect(lit({ tank: 0.5, flow: 0 })).toEqual([]);
  const [[scoop = 0], [drop = 0], [full = 0]] = [
    lit({ flow: 0.1 }),
    lit({ flow: -0.5 }),
    lit({ flow: 0, tank: 1 }),
  ] as [number[], number[], number[]];
  expect(scoop).toBeLessThan(drop);
  expect(drop).toBeLessThan(full);
});
