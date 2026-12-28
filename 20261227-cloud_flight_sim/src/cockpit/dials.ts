import { clamp } from '../math.ts';
import { around, DEGREE, type Pen, type Spot } from './pen.ts';

/** A round instrument on a panel. */
export type Dial = { at: Spot; radius: number };
export type Lamp = { at: Spot; name: string };
/** Everything on a panel that its shader has to know about. The first dial is the horizon. */
export type Panel = { dials: readonly Dial[]; lamps: readonly Lamp[] };

/** Lettering that names things. */
export const SMALL = { size: 0.012, width: 0.0019, align: 'centre' } as const;

export const TURN = 2 * Math.PI;
/** Dials sweep three quarters of a turn, starting at the lower left. */
const SWEEP = { from: -135 * DEGREE, to: 135 * DEGREE };

/** The angle of a share of the sweep. */
export const share = (value: number) => SWEEP.from + (SWEEP.to - SWEEP.from) * value;
/** Hands come to rest just beyond either end. */
export const limit = (angle: number) => clamp(angle, SWEEP.from - 0.06, SWEEP.to + 0.06);

/** A point straight above the middle of a dial, relative to its radius. */
export const beside = ({ at, radius }: Dial, up: number): Spot => [at[0], at[1] + radius * up];

type Scale = {
  /** Numbered divisions, and the steps within each. */
  marks: number;
  minor: number;
  count: (mark: number) => string | number;
  name: string;
  /** Whether they go all the way around, from the top. */
  round?: boolean;
  /** How far out the numbers stand, as a share of the radius. */
  inset?: number;
};

export function drawScale(
  pen: Pen,
  dial: Dial,
  { marks, minor, count, name, round = false, inset = 0.66 }: Scale,
) {
  const { at, radius } = dial;
  const size = radius * 0.12 + 0.007;
  const steps = marks * minor;
  for (let i = 0; i <= steps; i++) {
    const major = i % minor === 0;
    const angle = round ? (i / steps) * TURN : share(i / steps);
    const width = major ? 0.0055 : 0.0025;
    pen.ray(at, angle, radius * (major ? 0.84 : 0.9), radius * 0.98, { width });
    if (!major) continue;
    const [x, y] = around(at, radius * inset, angle);
    pen.text(count(i / minor), [x, y - size / 2], { size, width: 0.003, align: 'centre' });
  }
  pen.text(name, beside(dial, round ? 0.28 : -0.75), SMALL);
}

/** A card that turns under a fixed mark. */
export function drawCompass(pen: Pen, { at, radius }: Dial, heading: number) {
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
export function drawBank(pen: Pen, { at, radius }: Dial) {
  for (const mark of [-60, -45, -30, -20, -10, 0, 10, 20, 30, 45, 60]) {
    const major = mark % 30 === 0;
    const width = major ? 0.006 : 0.0035;
    pen.ray(at, mark * DEGREE, radius * (major ? 0.9 : 0.95), radius * 1.02, { width });
  }
}

/** A pointer to the sky, and the aircraft that the ball turns behind. */
export function drawHorizonMark(pen: Pen, { at, radius }: Dial, bank: number) {
  const [x, y] = at;
  pen.ray(at, -bank, radius * 0.74, radius * 0.87, { width: 0.018, tip: 0.001 });
  const amber = { warning: true, width: 0.007 };
  for (const side of [-1, 1]) {
    pen.path([[x + side * 0.095, y], [x + side * 0.04, y], [x + side * 0.02, y - 0.017]], amber); // biome-ignore format: one wing
  }
  pen.line(at, at, { ...amber, width: 0.011 });
}

/** A ball in a bent tube around a point, which rolls out of its middle when the aircraft slips. */
export function drawBall(pen: Pen, [x, y]: Spot, slip: number) {
  const radius = 0.3;
  const centre: Spot = [x, y + radius];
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

export function drawHand(
  pen: Pen,
  { at, radius }: Dial,
  angle: number,
  { length = 0.84, width = 0.009 } = {},
) {
  pen.ray(at, angle, -radius * 0.2, radius * length, { width, tip: 0.0015 });
  pen.line(at, at, { width: radius * 0.16, brightness: 0.3 });
}

/** The altimeter, whose long hand goes around once in 1000 metres. */
export function drawAltimeter(pen: Pen, dial: Dial, name: string) {
  drawScale(pen, dial, {
    marks: 10,
    minor: 5,
    name,
    count: (i) => (i === 10 ? '' : i),
    round: true,
  });
}
export function drawAltitude(pen: Pen, dial: Dial, altitude: number) {
  drawHand(pen, dial, (altitude / 10000) * TURN, { length: 0.5, width: 0.012 });
  drawHand(pen, dial, (altitude / 1000) * TURN);
}

/** A small mark on the scale for the lever, which the engine follows. */
export function drawLever(pen: Pen, { at, radius }: Dial, angle: number) {
  pen.ray(at, angle, radius * 0.8, radius, { width: 0.007, tip: 0.002, warning: true });
}

/** The names of lamps, each on a small black plate below its lamp. */
export function drawPlates(pen: Pen, lamps: readonly Lamp[]) {
  for (const { at, name } of lamps) {
    const [x, y] = [at[0], at[1] - 0.045];
    const half = name.length * 0.006;
    pen.line([x - half, y], [x + half, y], { width: 0.026, brightness: 0.03 });
    pen.text(name, [x, y - 0.0065], { ...SMALL, size: 0.013 });
  }
}
