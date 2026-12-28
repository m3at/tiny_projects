import { SCOOPING as WATER } from '../sim/afloat.ts';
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
  TURN,
} from './dials.ts';
import type { Pen } from './pen.ts';
import type { Readings } from './readings.ts';

/** Seen from the left seat: the pilot's instruments, those of the engines and tanks, and the first officer's. */
export const DIALS = {
  horizon: { at: [0, 0.1], radius: 0.14 },
  speed: { at: [-0.29, 0.135], radius: 0.1 },
  altitude: { at: [0.29, 0.135], radius: 0.1 },
  heading: { at: [-0.54, 0.13], radius: 0.1 },
  load: { at: [-0.29, -0.1], radius: 0.072 },
  climb: { at: [0.29, -0.1], radius: 0.072 },
  leftTorque: { at: [0.53, 0.165], radius: 0.07 },
  rightTorque: { at: [0.7, 0.165], radius: 0.07 },
  tank: { at: [0.615, -0.045], radius: 0.095 },
  oil: { at: [0.873, 0.165], radius: 0.053 },
  fuel: { at: [0.873, 0.015], radius: 0.053 },
  clock: { at: [-0.77, 0.165], radius: 0.055 },
  otherSpeed: { at: [1.09, 0.13], radius: 0.1 },
  otherAltitude: { at: [1.36, 0.13], radius: 0.1 },
} as const satisfies Record<string, Dial>;

export const LAMPS = [
  { at: [-0.195, 0.303], name: 'STALL' },
  { at: [0.195, 0.303], name: 'PULL UP' },
  { at: [-0.41, 0.303], name: 'MANUAL' },
] as const satisfies Lamp[];

/** Ends of the scales, in km/h, m/s, g and tonnes. */
const FULL = { speed: 500, climb: 30, load: [-2, 6], tank: 6 } as const;
/** Speeds in km/h at which the tanks can be filled, and the one never to exceed. */
const SCOOPING = [WATER.from, WATER.to].map((v) => Math.round(v * 3.6)) as [number, number];
const FASTEST = 430;

/** Words on small plates, which light up. */
function drawTelltales(pen: Pen, { flow, tank }: Readings) {
  const words: [string, boolean][] = [
    ['SCOOP', flow > 0.001],
    ['DROP', flow < -0.001],
    ['FULL', tank > 0.99],
  ];
  words.forEach(([word, on], i) => {
    const [x, y] = [0.505 + 0.11 * i, 0.3];
    pen.line([x - 0.034, y], [x + 0.034, y], { width: 0.034, brightness: 0.02 });
    pen.line([x - 0.034, y], [x + 0.034, y], { width: 0.027, brightness: on ? 1.7 : 0.07, warning: i === 1 }); // biome-ignore format: one lamp
    pen.text(word, [x, y - 0.0085], { size: 0.017, width: 0.0028, align: 'centre', brightness: on ? 0.04 : 0.45 }); // biome-ignore format: one word
  });
}

/** What the crew has to know, on a white card below the clock. */
function drawPlacard(pen: Pen) {
  const [x, y] = [-0.77, 0.07];
  for (let i = 0; i < 13; i++) {
    const line = y - 0.005 * i;
    pen.line([x - 0.044, line], [x + 0.044, line], { width: 0.025, brightness: 0.75 });
  }
  ['SCOOP', SCOOPING.join('-'), 'NEVER', 'OVER 430'].forEach((words, i) => {
    pen.text(words, [x, y - 0.02 * i - 0.006], { ...SMALL, brightness: 0.04 });
  });
}

/** The magnetic compass on the post between the panes: a drum, of which 70° show. */
function drawDrum(pen: Pen, heading: number) {
  const [x, y] = [0.785, 0.97];
  for (let mark = 0; mark < 36; mark++) {
    const angle = Math.atan2(Math.sin(mark * (TURN / 36) - heading), Math.cos(mark * (TURN / 36) - heading)); // biome-ignore format: a difference
    if (Math.abs(angle) > 0.6) continue;
    const at = x + 0.078 * Math.sin(angle);
    const major = mark % 3 === 0;
    pen.line([at, y - 0.021], [at, y - (major ? 0.009 : 0.014)], { width: 0.002 });
    const name = { 0: 'N', 9: 'E', 18: 'S', 27: 'W' }[mark] ?? mark;
    if (major) pen.text(name, [at, y - 0.002], { size: 0.018, width: 0.0028, align: 'centre' });
  }
  pen.line([x, y - 0.024], [x, y + 0.024], { width: 0.002, warning: true });
}

/** Paint and hands of the round instruments. Their metal and glass are in panel.wgsl. */
export function drawScooper(pen: Pen, readings: Readings) {
  const { speed, altitude, climb, load, throttle, power, heading, bank, slip, tank, time } =
    readings;
  const torques = [DIALS.leftTorque, DIALS.rightTorque];
  const speeds = [DIALS.speed, DIALS.otherSpeed];
  const altitudes = [DIALS.altitude, DIALS.otherAltitude];
  drawPlates(pen, LAMPS);
  drawTelltales(pen, readings);
  drawDrum(pen, heading);
  drawPlacard(pen);

  for (const dial of speeds) {
    const { at, radius } = dial;
    drawScale(pen, dial, { marks: 5, minor: 5, name: 'KM/H', count: (i) => i });
    pen.text('X100', beside(dial, -0.27), SMALL);
    const [from, to] = SCOOPING.map((v) => share(v / FULL.speed)) as [number, number];
    pen.arc(at, radius * 0.985, from, to, { width: 0.006, brightness: 0.8 });
    pen.arc(at, radius * 0.985, share(FASTEST / FULL.speed), share(1), { width: 0.006, warning: true }); // biome-ignore format: one arc
  }
  for (const dial of altitudes) drawAltimeter(pen, dial, 'M');
  drawScale(pen, DIALS.climb, { marks: 6, minor: 5, name: 'M/S', count: (i) => Math.abs(i - 3) * 10 }); // biome-ignore format: a row of dials
  drawScale(pen, DIALS.load, { marks: 4, minor: 4, name: 'G', count: (i) => i * 2 - 2 });
  for (const dial of torques)
    drawScale(pen, dial, { marks: 4, minor: 5, name: '', count: (i) => (i % 2 ? '' : i * 25) });
  drawScale(pen, DIALS.tank, { marks: 6, minor: 5, name: 'WATER', count: (i) => i });
  pen.text('T', beside(DIALS.tank, 0.17), SMALL);
  drawScale(pen, DIALS.oil, { marks: 2, minor: 5, name: '', count: (i) => i * 60 });
  drawScale(pen, DIALS.fuel, {
    marks: 2,
    minor: 4,
    name: '',
    count: (i) => ['E', '1/2', 'F'][i] ?? '',
  });
  drawScale(pen, DIALS.clock, { marks: 4, minor: 3, name: '', count: (i) => i * 3 || 12, round: true }); // biome-ignore format: a row of dials
  for (const [name, dial] of [
    ['TORQUE', DIALS.leftTorque],
    ['TORQUE', DIALS.rightTorque],
    ['OIL', DIALS.oil],
    ['FUEL', DIALS.fuel],
  ] as const) {
    pen.text(name, beside(dial, -0.82), { size: 0.0095, width: 0.0016, align: 'centre' });
  }
  drawCompass(pen, DIALS.heading, heading);
  drawBank(pen, DIALS.horizon);
  // The level in the tanks, as a band that grows along the scale.
  if (tank > 0.005) {
    pen.arc(DIALS.tank.at, DIALS.tank.radius * 0.45, share(0), share(tank), { width: 0.012 });
  }

  // Everything from here on stands above the faces and throws a shadow.
  pen.raise();
  drawHorizonMark(pen, DIALS.horizon, bank);
  drawBall(pen, [0, -0.145], slip);
  for (const dial of speeds) drawHand(pen, dial, limit(share(speed / FULL.speed)));
  drawHand(pen, DIALS.load, limit(share((load - FULL.load[0]) / (FULL.load[1] - FULL.load[0]))));
  drawHand(pen, DIALS.climb, limit(share(0.5 + climb / (2 * FULL.climb))));
  torques.forEach((dial, i) => {
    drawLever(pen, dial, share(throttle));
    // No two engines are quite alike.
    drawHand(pen, dial, share(power * (0.94 + 0.02 * i + 0.006 * Math.sin(time * (1.3 + i)))));
  });
  drawHand(pen, DIALS.tank, share(tank), { length: 0.9, width: 0.011 });
  drawHand(pen, DIALS.oil, share(0.55 + 0.12 * power));
  drawHand(pen, DIALS.fuel, share(0.78));
  for (const [period, length] of [
    [43200, 0.5],
    [3600, 0.8],
    [60, 0.9],
  ] as const) {
    // biome-ignore format: hours, minutes, seconds
    const passed = 37000 + time;
    drawHand(pen, DIALS.clock, ((passed % period) / period) * TURN, { length, width: 0.006 });
  }
  for (const dial of altitudes) drawAltitude(pen, dial, altitude);
}
