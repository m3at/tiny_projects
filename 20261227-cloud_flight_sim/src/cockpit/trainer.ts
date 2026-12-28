import { clamp } from '../math.ts';
import { around, DEGREE, type Pen, type Spot } from './pen.ts';
import type { Readings } from './readings.ts';

type Dial = { at: Spot; radius: number };

/** Where everything is on the panel, whose upper edge is 0.385 above its origin. */
export const DIALS = {
  horizon: { at: [0, 0.09], radius: 0.16 },
  speed: { at: [-0.36, 0.115], radius: 0.125 },
  altitude: { at: [0.36, 0.115], radius: 0.125 },
  climb: { at: [0.67, 0.095], radius: 0.11 },
  heading: { at: [-0.67, 0.095], radius: 0.11 },
  load: { at: [-0.22, -0.155], radius: 0.075 },
  power: { at: [0.22, -0.155], radius: 0.075 },
} as const satisfies Record<string, Dial>;

export const LAMPS = [
  { at: [-0.2, 0.296], name: 'STALL' },
  { at: [0.2, 0.296], name: 'PULL UP' },
  { at: [0.44, -0.11], name: 'MANUAL' },
] as const satisfies { at: Spot; name: string }[];

/** Lettering that names things. */
const SMALL = { size: 0.012, width: 0.0019, align: 'centre' } as const;

/** Dials sweep three quarters of a turn, starting at the lower left. */
const SWEEP = { from: -135 * DEGREE, to: 135 * DEGREE };

/** Paint and hands of the round instruments. Their metal and glass are in panel.wgsl. */
export function drawTrainer(pen: Pen, readings: Readings) {
  const { speed, altitude, climb, load, throttle, power, heading, bank, slip } = readings;
  const turn = 2 * Math.PI;
  for (const { at, name } of LAMPS) {
    // On a small black plate.
    const [x, y] = [at[0], at[1] - 0.045];
    const half = name.length * 0.006;
    pen.line([x - half, y], [x + half, y], { width: 0.026, brightness: 0.03 });
    pen.text(name, [x, y - 0.0065], { ...SMALL, size: 0.013 });
  }

  drawScale(pen, DIALS.speed, { marks: 8, minor: 4, name: 'KM/H', count: (i) => (i % 2 ? '' : i) });
  drawScale(pen, DIALS.load, { marks: 5, minor: 4, name: 'G', count: (i) => i * 4 - 4 });
  drawScale(pen, DIALS.power, { marks: 4, minor: 5, name: 'POWER', count: (i) => ['0', '', '50', '', '100'][i] ?? '' }); // biome-ignore format: a row of dials
  drawScale(pen, DIALS.climb, { marks: 6, minor: 4, name: 'M/S', count: (i) => Math.abs(i - 3) * 20 }); // biome-ignore format: a row of dials
  drawScale(pen, DIALS.altitude, { marks: 10, minor: 5, name: 'M', count: (i) => (i === 10 ? '' : i), sweep: { from: 0, to: turn } }); // biome-ignore format: a row of dials
  pen.text('X100', beside(DIALS.speed, -0.24), SMALL);
  // Red from 700 km/h.
  const { at, radius } = DIALS.speed;
  pen.arc(at, radius * 0.985, share(7 / 8), share(1), { width: 0.006, warning: true });
  drawCompass(pen, heading);
  drawBank(pen);

  // Everything from here on stands above the faces and throws a shadow.
  pen.raise();
  drawHorizonMark(pen, bank);
  drawBall(pen, slip);
  const { from } = SWEEP;
  drawHand(pen, DIALS.speed, limit(from + (speed / 800) * (SWEEP.to - from)));
  drawHand(pen, DIALS.load, limit(share((load + 4) / 20)));
  drawHand(pen, DIALS.climb, limit(share((climb + 60) / 120)));
  // A small mark for the lever, which the engine follows.
  pen.ray(DIALS.power.at, share(throttle), DIALS.power.radius * 0.8, DIALS.power.radius, { width: 0.007, tip: 0.002, warning: true }); // biome-ignore format: one symbol
  drawHand(pen, DIALS.power, share(power));
  drawHand(pen, DIALS.altitude, (altitude / 10000) * turn, { length: 0.5, width: 0.013 });
  drawHand(pen, DIALS.altitude, (altitude / 1000) * turn);
}

const share = (value: number) => SWEEP.from + (SWEEP.to - SWEEP.from) * value;
const limit = (angle: number) => clamp(angle, SWEEP.from - 0.06, SWEEP.to + 0.06);

/** A point straight above the middle of a dial, relative to its radius. */
const beside = ({ at, radius }: Dial, up: number): Spot => [at[0], at[1] + radius * up];

type Scale = {
  /** Numbered divisions, and the steps within each. */
  marks: number;
  minor: number;
  count: (mark: number) => string | number;
  name: string;
  sweep?: { from: number; to: number };
};

function drawScale(pen: Pen, dial: Dial, { marks, minor, count, name, sweep = SWEEP }: Scale) {
  const { at, radius } = dial;
  const size = radius * 0.12 + 0.007;
  const steps = marks * minor;
  for (let i = 0; i <= steps; i++) {
    const major = i % minor === 0;
    const angle = sweep.from + ((sweep.to - sweep.from) * i) / steps;
    const width = major ? 0.0055 : 0.0025;
    pen.ray(at, angle, radius * (major ? 0.84 : 0.9), radius * 0.98, { width });
    if (!major) continue;
    const [x, y] = around(at, radius * 0.66, angle);
    pen.text(count(i / minor), [x, y - size / 2], { size, width: 0.003, align: 'centre' });
  }
  pen.text(name, beside(dial, sweep === SWEEP ? -0.75 : 0.28), SMALL);
}

/** A card that turns under a fixed mark. */
function drawCompass(pen: Pen, heading: number) {
  const { at, radius } = DIALS.heading;
  const names: Record<number, string> = { 0: 'N', 90: 'E', 180: 'S', 270: 'W' };
  for (let mark = 0; mark < 360; mark += 10) {
    const angle = mark * DEGREE - heading;
    const major = mark % 30 === 0;
    const width = major ? 0.0045 : 0.0025;
    pen.ray(at, angle, radius * (major ? 0.8 : 0.87), radius * 0.94, { width });
    const name = names[mark];
    if (!major) continue;
    const [x, y] = around(at, radius * 0.6, angle);
    const size = name ? 0.025 : 0.0135;
    const weight = name ? 0.0042 : 0.0022;
    pen.text(name ?? mark / 10, [x, y - size / 2], { size, width: weight, align: 'centre' });
  }
  // The aircraft, seen from above.
  const [x, y] = at;
  const amber = { warning: true, width: 0.005 };
  pen.line([x, y + 0.024], [x, y - 0.02], amber);
  pen.line([x - 0.02, y + 0.004], [x + 0.02, y + 0.004], amber);
  pen.line([x - 0.009, y - 0.018], [x + 0.009, y - 0.018], amber);
  pen.ray(at, 0, radius * 0.82, radius * 1.02, { width: 0.004, tip: 0.012, warning: true });
}

/** Marks for the bank around the ball of the horizon. */
function drawBank(pen: Pen) {
  const { at, radius } = DIALS.horizon;
  for (const mark of [-60, -45, -30, -20, -10, 0, 10, 20, 30, 45, 60]) {
    const major = mark % 30 === 0;
    const width = major ? 0.006 : 0.0035;
    pen.ray(at, mark * DEGREE, radius * (major ? 0.9 : 0.95), radius * 1.02, { width });
  }
}

/** A pointer to the sky, and the aircraft that the ball turns behind. */
function drawHorizonMark(pen: Pen, bank: number) {
  const { at, radius } = DIALS.horizon;
  const [x, y] = at;
  pen.ray(at, -bank, radius * 0.74, radius * 0.87, { width: 0.018, tip: 0.001 });
  const amber = { warning: true, width: 0.007 };
  for (const side of [-1, 1]) {
    pen.path([[x + side * 0.095, y], [x + side * 0.04, y], [x + side * 0.02, y - 0.017]], amber); // biome-ignore format: one wing
  }
  pen.line(at, at, { ...amber, width: 0.011 });
}

/** A ball in a bent tube, which rolls out of its middle when the aircraft slips. */
function drawBall(pen: Pen, slip: number) {
  const radius = 0.3;
  const centre: Spot = [0, -0.16 + radius];
  const spread = 0.24;
  const tube = [Math.PI - spread, Math.PI + spread] as const;
  pen.arc(centre, radius, ...tube, { width: 0.036, brightness: 0.55 });
  pen.arc(centre, radius, ...tube, { width: 0.03, brightness: 0.12 });
  const rolled = clamp(slip * 1.4, -spread, spread);
  const ball = around(centre, radius, Math.PI - rolled);
  pen.line(ball, ball, { width: 0.025 });
  for (const mark of [-0.055, 0.055]) {
    pen.ray(centre, Math.PI + mark, radius - 0.016, radius + 0.016, { width: 0.003 });
  }
}

function drawHand(
  pen: Pen,
  { at, radius }: Dial,
  angle: number,
  { length = 0.84, width = 0.009 } = {},
) {
  pen.ray(at, angle, -radius * 0.2, radius * length, { width, tip: 0.0015 });
  pen.line(at, at, { width: radius * 0.16, brightness: 0.3 });
}
