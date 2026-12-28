import { clamp } from '../math.ts';
import { around, DEGREE, type Pen, type Spot } from './pen.ts';
import type { Readings } from './readings.ts';

/** The display of a modern fighter: symbols that lie on the world, between tapes for the numbers. */
export function drawFighter(pen: Pen, readings: Readings) {
  drawLadder(pen, readings);
  drawPath(pen, readings);

  // The nose of the aircraft itself.
  pen.path([[-0.045, 0], [-0.02, 0], [-0.01, -0.016], [0, 0], [0.01, -0.016], [0.02, 0], [0.045, 0]]); // biome-ignore format: one symbol

  drawHeading(pen, readings.heading, [0, 0.49]);
  drawTape(pen, readings.speed, [-0.47, 0], -1, { step: 20, label: 100, span: 240 });
  drawTape(pen, readings.altitude, [0.47, 0], 1, { step: 20, label: 100, span: 240 });
  drawBank(pen, readings.bank);

  const small = { size: 0.03 };
  const { mach, load, alpha, throttle, climb, height, assist, time } = readings;
  pen.text(`M ${mach.toFixed(2)}`, [-0.6, -0.33], small);
  pen.text(`G ${load.toFixed(1)}`, [-0.6, -0.38], small);
  pen.text(`A ${(alpha / DEGREE).toFixed(1)}`, [-0.6, -0.43], small);
  if (readings.afterburner > 0.1) pen.text('A/B', [-0.6, -0.49], { size: 0.034 });
  else pen.text(`PWR ${Math.round(throttle * 100)}`, [-0.6, -0.48], small);
  const rate = Math.round(climb);
  pen.text(`${rate < 0 ? '-' : '+'}${Math.abs(rate)}`, [0.6, -0.33], {
    ...small,
    align: 'right',
  });
  if (height < 600) {
    pen.text(`R ${Math.max(height, 0).toFixed(0)}`, [0.6, -0.38], { ...small, align: 'right' });
  }
  if (!assist) pen.text('MANUAL', [0.6, -0.48], { ...small, align: 'right' });

  const lit = time % 0.4 < 0.26;
  const alarm = { warning: true, width: 0.004 };
  if (readings.pullUp) {
    if (lit) {
      pen.line([-0.2, -0.2], [0.2, 0.2], alarm);
      pen.line([-0.2, 0.2], [0.2, -0.2], alarm);
    }
    pen.text('PULL UP', [0, -0.38], { ...alarm, size: 0.045, align: 'centre' });
  } else if (readings.stalled || readings.recovering) {
    const text = readings.stalled ? 'STALL' : 'SPEED';
    if (lit) pen.text(text, [0, -0.38], { ...alarm, size: 0.045, align: 'centre' });
  }
}

/** Lines at every 5 degrees of climb, which lie on the world as seen through the glass. */
function drawLadder(pen: Pen, { rung, pitch, bank }: Readings) {
  const nearest = Math.round(pitch / DEGREE / 5) * 5;
  for (let degrees = nearest - 25; degrees <= nearest + 25; degrees += 5) {
    if (Math.abs(degrees) > 85) continue;
    const steepness = degrees * DEGREE;
    const reach = degrees === 0 ? 0.24 : 0.13;
    for (const side of [-1, 1]) {
      const [from, to] = [rung(steepness, side * 0.05), rung(steepness, side * reach)];
      if (!from || !to || outside(from, 0.36) || outside(to, 0.42)) continue;
      if (degrees >= 0) {
        pen.line(from, to);
      } else {
        // Dashes below the horizon.
        const between = (t: number): Spot => [
          from[0] + (to[0] - from[0]) * t,
          from[1] + (to[1] - from[1]) * t,
        ];
        for (const t of [0, 0.36, 0.72]) pen.line(between(t), between(t + 0.24));
      }
      if (degrees === 0) continue;
      // Ends point to the horizon.
      const tick = around(to, 0.022, -bank + (degrees > 0 ? Math.PI : 0));
      pen.line(to, tick);
      const label = around(to, 0.035, -bank + (side * Math.PI) / 2);
      pen.text(Math.abs(degrees), [label[0], label[1] - 0.012], { size: 0.027, align: 'centre' });
    }
  }
}

/** Where the aircraft is really going: a circle with wings. It flashes at the edge of the glass. */
function drawPath(pen: Pen, { path, time }: Readings) {
  if (!path) return;
  const beyond = Math.max(Math.hypot(...path) / 0.36, 1);
  if (beyond > 1 && time % 0.3 < 0.12) return;
  const [x, y] = [path[0] / beyond, path[1] / beyond];
  const bold = { width: 0.003 };
  pen.circle([x, y], 0.017, bold);
  pen.line([x - 0.05, y], [x - 0.017, y], bold);
  pen.line([x + 0.017, y], [x + 0.05, y], bold);
  pen.line([x, y + 0.017], [x, y + 0.036], bold);
}

function drawHeading(pen: Pen, heading: number, [x, y]: Spot) {
  const degrees = heading / DEGREE;
  const scale = 0.0095;
  for (let mark = Math.ceil((degrees - 24) / 5) * 5; mark <= degrees + 24; mark += 5) {
    const offset = (mark - degrees) * scale;
    const style = { brightness: Math.min((0.24 - Math.abs(offset)) * 12, 1) };
    const major = mark % 10 === 0;
    pen.line([x + offset, y], [x + offset, y + (major ? 0.022 : 0.012)], style);
    if (major) {
      const text = String(((mark + 360) % 360) / 10).padStart(2, '0');
      pen.text(text, [x + offset, y + 0.033], { ...style, size: 0.027, align: 'centre' });
    }
  }
  pen.path([[x - 0.012, y - 0.02], [x, y - 0.004], [x + 0.012, y - 0.02]]); // biome-ignore format: one symbol
  const reading = String(Math.round(degrees) % 360).padStart(3, '0');
  pen.text(reading, [x, y - 0.058], { size: 0.03, align: 'centre' });
}

/** A moving scale whose present value stands in a box. `side` is where its numbers are. */
function drawTape(
  pen: Pen,
  value: number,
  [x, y]: Spot,
  side: 1 | -1,
  { step, label, span }: { step: number; label: number; span: number },
) {
  const half = 0.24;
  const align = side < 0 ? 'right' : 'left';
  for (let mark = Math.ceil((value - span) / step) * step; mark <= value + span; mark += step) {
    if (mark < 0) continue;
    const offset = ((mark - value) / span) * half;
    const brightness = Math.min((half - Math.abs(offset)) * 14, 1);
    // Room for the box.
    if (Math.abs(offset) < 0.034) continue;
    const major = mark % label === 0;
    pen.line([x, y + offset], [x + side * (major ? 0.026 : 0.014), y + offset], { brightness });
    if (major) {
      pen.text(mark, [x + side * 0.036, y + offset - 0.011], { size: 0.026, align, brightness });
    }
  }
  const text = String(Math.round(value));
  pen.path([
    [x, y],
    [x + side * 0.02, y + 0.028],
    [x + side * 0.175, y + 0.028],
    [x + side * 0.175, y - 0.028],
    [x + side * 0.02, y - 0.028],
    [x, y],
  ]);
  pen.text(text, [x + (side < 0 ? -0.024 : 0.163), y - 0.016], { size: 0.032, align: 'right' });
}

function drawBank(pen: Pen, bank: number) {
  for (const mark of [-45, -30, -20, -10, 0, 10, 20, 30, 45]) {
    const length = mark % 30 === 0 ? 0.026 : 0.015;
    pen.ray([0, 0], Math.PI - mark * DEGREE, 0.47, 0.47 + length);
  }
  const angle = Math.PI - clamp(bank, -50 * DEGREE, 50 * DEGREE);
  const tip = around([0, 0], 0.465, angle);
  const base = [-0.028, 0.028].map((aside) => around([0, 0], 0.437, angle + aside));
  pen.path([tip, ...base, tip]);
}

const outside = ([x, y]: Spot, half: number) =>
  Math.abs(x) > half || Math.abs(y) > Math.min(half, 0.3);
