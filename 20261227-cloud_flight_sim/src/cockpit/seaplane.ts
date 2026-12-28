import { clamp } from '../math.ts';
import { AIRFRAMES } from '../sim/airframe.ts';
import {
  beside,
  type Dial,
  drawAltimeter,
  drawBall,
  drawBank,
  drawHand,
  drawHorizonMark,
  drawLever,
  drawScale,
  type Lamp,
  limit,
  SMALL,
  share,
  TURN,
} from './dials.ts';
import { DEGREE, type Pen, type Spot } from './pen.ts';
import type { Readings } from './readings.ts';

/** The angle of attack stands above everything else, as it is what the pilot flies by. */
export const DIALS = {
  horizon: { at: [0, -0.045], radius: 0.108 },
  alpha: { at: [0, 0.238], radius: 0.106 },
  speed: { at: [-0.335, 0.095], radius: 0.158 },
  altitude: { at: [0.335, 0.095], radius: 0.158 },
  water: { at: [-0.68, 0.02], radius: 0.112 },
  power: { at: [0.68, 0.02], radius: 0.112 },
} as const satisfies Record<string, Dial>;

export const LAMPS = [
  { at: [-0.165, 0.305], name: 'STALL' },
  { at: [0.165, 0.305], name: 'PULL UP' },
  { at: [0.2, -0.165], name: 'MANUAL' },
  { at: [-0.2, -0.165], name: 'AFLOAT' },
] as const satisfies Lamp[];

/** Paint and hands of the instruments. The coloured bands on their faces are in panel_seaplane.wgsl. */
export function drawSeaplane(pen: Pen, readings: Readings) {
  const { speed, altitude, climb, throttle, power, heading, bank, slip, alpha } = readings;
  for (const { at, name } of LAMPS) pen.text(name, [at[0], at[1] - 0.047], SMALL);

  drawScale(pen, DIALS.speed, { marks: 8, minor: 5, name: 'KM/H', count: (i) => (i % 2 ? '' : i * 50), inset: 0.6 }); // biome-ignore format: a row of dials
  drawAltimeter(pen, DIALS.altitude, '');
  drawScale(pen, DIALS.power, { marks: 6, minor: 2, name: 'POWER', count: (i) => ['', '0', '', '', '', '', '100'][i] ?? '' }); // biome-ignore format: a row of dials
  drawBank(pen, DIALS.horizon);

  const { at } = DIALS.altitude;
  const digits = { size: 0.024, width: 0.0034, align: 'centre' } as const;
  pen.text(`${Math.max(Math.round(altitude), 0)} M`, [at[0], at[1] - 0.054], digits);
  const rate = Math.round(climb);
  const sign = rate > 0 ? '+' : '';
  pen.text(`${sign}${rate} M/S`, [at[0], at[1] + 0.043], { ...SMALL, size: 0.015 });
  pen.text('AOA', [DIALS.alpha.at[0] - 0.038, DIALS.alpha.at[1] - 0.07], SMALL);
  drawWater(pen, DIALS.water, readings);

  // Everything from here on stands above the faces and throws a shadow.
  pen.raise();
  drawHorizonMark(pen, DIALS.horizon, bank);
  const course = String(Math.round(heading / DEGREE) % 360).padStart(3, '0');
  pen.text(course, beside(DIALS.horizon, -0.78), { size: 0.02, width: 0.003, align: 'centre' });
  drawBall(pen, [0, -0.215], slip);
  drawWing(pen, DIALS.alpha, alpha);
  drawHand(pen, DIALS.speed, limit(share(speed / 400)));
  drawHand(pen, DIALS.altitude, (altitude / 1000) * TURN);
  // Gliding with the lever closed, the propeller turns the motor and charges the battery.
  const charge = throttle < 0.02 ? clamp((speed - 60) / 250, 0, 1) * 0.2 : 0;
  const onPower = (value: number) => share((value + 0.2) / 1.2);
  drawLever(pen, DIALS.power, onPower(throttle));
  drawHand(pen, DIALS.power, limit(onPower(power - charge)));
}

/** The section of a wing that tilts like the real one. Its nose stands steeply where the flow breaks away. */
function drawWing(pen: Pen, { at, radius }: Dial, alpha: number) {
  const part = clamp(alpha / AIRFRAMES.seaplane.limits.alpha, -0.3, 1.25);
  const angle = (95 - 75 * part) * DEGREE;
  pen.ray(at, angle, -radius * 0.62, radius * 0.5, { width: 0.002, tip: 0.026 });
  pen.line(at, at, { width: 0.012, brightness: 0.2 });
}

/** The hull from the side, and the water rising towards it over the last 30 metres. */
function drawWater(pen: Pen, { at, radius }: Dial, { height, time }: Readings) {
  const spot = (x: number, y: number): Spot => [at[0] + x * radius, at[1] + y * radius];
  /** The aircraft from its left, by metres behind and above its centre of gravity, and how thick it is there. */
  const shape = [
    [-2.55, -0.72, 0.32, 0.2, -0.72, 0.6], // hull
    [0.2, -0.78, 0.45, 3.2, -0.5, 0.2], // boom
    [3, -0.4, 0.55, 3.55, 0.7, 0.4], // fin
    [3.1, 0.84, 0.1, 4, 0.84, 0.1],
    [0, -0.6, 0.9, 0.2, 0.3, 0.6], // pylon
    [-0.3, 0.4, 0.55, 0.6, 0.4, 0.4], // motor
    [0.95, -0.4, 0.08, 0.95, 1.2, 0.08], // propeller
    [-2.4, -0.45, 0.08, -1.5, 0.08, 0.08], // windscreen
    [-1.5, 0.08, 0.08, -0.4, 0.5, 0.08],
  ];
  for (const [z = 0, y = 0, width = 0, aft = 0, up = 0, tip = 0] of shape) {
    const place = (a: number, b: number) => spot((0.5 - a) * 0.2, 0.2 + (b + 1) * 0.2);
    pen.line(place(z, y), place(aft, up), { width: width * 0.022, tip: tip * 0.022 });
  }
  /** Where the surface is on the dial when it is some metres below the keel. */
  const depth = (metres: number) =>
    metres < 0 ? 0.2 - 0.2 * metres : 0.2 - 0.36 * Math.log1p(metres / 2);
  for (const mark of [0, 2, 5, 10, 20]) {
    const y = depth(mark);
    const x = Math.sqrt(0.94 - y * y);
    pen.line(spot(x - 0.12, y), spot(x, y), { width: 0.003 });
    pen.text(mark, spot(x - 0.18, y - 0.045), { size: 0.0105, width: 0.0016, align: 'right' });
  }
  const surface = depth(height + (AIRFRAMES.seaplane.hull?.keel ?? 0));
  for (let row = 0; row < 6; row++) {
    const y = surface - row * 0.12;
    if (y < -0.85) break;
    const half = Math.sqrt(0.8 - y * y);
    const wave = Array.from({ length: 13 }, (_, i): Spot => {
      const x = -half + (i / 12) * half * (row ? 1.4 : 1.55);
      return spot(x, y + 0.022 * Math.sin(x * 11 + time * 2.4 + row * 2));
    });
    pen.path(wave, { width: row ? 0.003 : 0.0045, brightness: 0.9 / (1 + row) });
  }
}
