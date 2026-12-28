import {
  beside,
  type Dial,
  drawAltimeter,
  drawAltitude,
  drawBall,
  drawBank,
  drawCompass,
  drawHand,
  drawHorizonMark,
  drawLever,
  drawPlates,
  drawScale,
  type Lamp,
  limit,
  SMALL,
  share,
} from './dials.ts';
import type { Pen } from './pen.ts';
import type { Readings } from './readings.ts';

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
] as const satisfies Lamp[];

/** Paint and hands of the round instruments. Their metal and glass are in panel.wgsl. */
export function drawTrainer(pen: Pen, readings: Readings) {
  const { speed, altitude, climb, load, throttle, power, heading, bank, slip } = readings;
  drawPlates(pen, LAMPS);

  drawScale(pen, DIALS.speed, { marks: 8, minor: 4, name: 'KM/H', count: (i) => (i % 2 ? '' : i) });
  drawScale(pen, DIALS.load, { marks: 6, minor: 4, name: 'G', count: (i) => i * 4 - 8 });
  drawScale(pen, DIALS.power, { marks: 4, minor: 5, name: 'POWER', count: (i) => (i % 2 ? '' : i * 25) }); // biome-ignore format: a row of dials
  drawScale(pen, DIALS.climb, { marks: 6, minor: 4, name: 'M/S', count: (i) => Math.abs(i - 3) * 40 }); // biome-ignore format: a row of dials
  drawAltimeter(pen, DIALS.altitude, 'M');
  pen.text('X100', beside(DIALS.speed, -0.24), SMALL);
  // Red from 700 km/h.
  const { at, radius } = DIALS.speed;
  pen.arc(at, radius * 0.985, share(7 / 8), share(1), { width: 0.006, warning: true });
  drawCompass(pen, DIALS.heading, heading);
  drawBank(pen, DIALS.horizon);

  // Everything from here on stands above the faces and throws a shadow.
  pen.raise();
  drawHorizonMark(pen, DIALS.horizon, bank);
  drawBall(pen, [0, -0.16], slip);
  drawHand(pen, DIALS.speed, limit(share(speed / 800)));
  drawHand(pen, DIALS.load, limit(share((load + 8) / 24)));
  drawHand(pen, DIALS.climb, limit(share((climb + 120) / 240)));
  drawLever(pen, DIALS.power, share(throttle));
  drawHand(pen, DIALS.power, share(power));
  drawAltitude(pen, DIALS.altitude, altitude);
}
