/** Coordinates on a display: 1 is half the height of the view at full scale, +x right, +y up. */
export type Spot = readonly [x: number, y: number];

export const DEGREE = Math.PI / 180;

/** Numbers per stroke: both ends, half the width at each, brightness, and whether it warns. */
export const STROKE_FLOATS = 8;
export const MAX_STROKES = 2048;

/** Glyphs as pen strokes over a grid 4 wide and 6 high, each point written as two digits. */
const GLYPHS: Record<string, string> = {
  ' ': '',
  '0': '1030414536160501 10',
  '1': '152620 1030',
  '2': '05163645440040',
  '3': '05163645443323 334241301001',
  '4': '30360242',
  '5': '46060333424130 301001',
  '6': '3616050110304142331302',
  '7': '064610',
  '8': '1333444536160504 1302011030414233',
  '9': '1030414536160504133344',
  A: '0004264440 0242',
  B: '00063645443303 3342413000',
  C: '4536160501103041',
  D: '00062644422000',
  E: '46060040 0333',
  F: '460600 0333',
  G: '45361605011030414323',
  H: '0006 4046 0343',
  I: '1030 1636 2026',
  K: '0006 4603 0340',
  L: '060040',
  M: '0006234640',
  N: '00064046',
  O: '1030414536160501 10',
  P: '000636454433 03',
  Q: '1030414536160501 10 2240',
  R: '000636454433 03 2340',
  S: '45361605041333424130 1001',
  T: '0646 2620',
  U: '06011030 4146 3041',
  V: '062046',
  W: '0610243046',
  X: '0046 0640',
  Y: '062346 2320',
  '+': '2125 0343',
  '-': '0343',
  '.': '2021',
  '/': '0046',
};
/** From one letter to the next, relative to a cell of the grid. */
const ADVANCE = 5.6;

const polylines = Object.fromEntries(
  Object.entries(GLYPHS).map(([letter, strokes]) => [
    letter,
    strokes.split(' ').map((stroke) => {
      const points: Spot[] = [];
      for (let i = 0; i < stroke.length; i += 2) {
        points.push([Number(stroke[i]), Number(stroke[i + 1])]);
      }
      return points;
    }),
  ]),
);

type Style = {
  width?: number;
  /** Width at the far end, if it differs. */
  tip?: number;
  brightness?: number;
  warning?: boolean;
};
type Text = Style & { size?: number; align?: 'left' | 'centre' | 'right' };

/** Collects the strokes of one image. Moved pens write to the same sheet. */
export class Pen {
  count = 0;
  /** Strokes from this one on stand above the others. */
  raised = 0;
  readonly strokes = new Float32Array(MAX_STROKES * STROKE_FLOATS);

  clear() {
    this.count = this.raised = 0;
  }

  raise() {
    this.raised = this.count;
  }

  line([ax, ay]: Spot, [bx, by]: Spot, style: Style = {}) {
    if (this.count === MAX_STROKES) return;
    const { width = 0.0026, tip = width, brightness = 1, warning = false } = style;
    const stroke = [ax, ay, bx, by, width / 2, tip / 2, brightness, Number(warning)];
    this.strokes.set(stroke, this.count++ * STROKE_FLOATS);
  }

  path(points: readonly Spot[], style?: Style) {
    points.slice(1).forEach((point, i) => {
      this.line(points[i] as Spot, point, style);
    });
  }

  /** An arc between two angles, clockwise from straight up, in radians. */
  arc(centre: Spot, radius: number, from: number, to: number, style?: Style) {
    const steps = Math.max(Math.ceil((Math.abs(to - from) * Math.sqrt(radius)) / 0.07), 2);
    this.path(
      Array.from({ length: steps + 1 }, (_, i) =>
        around(centre, radius, from + ((to - from) * i) / steps),
      ),
      style,
    );
  }

  circle(centre: Spot, radius: number, style?: Style) {
    this.arc(centre, radius, 0, 2 * Math.PI, style);
  }

  /** Part of the ray at an angle: a tick, a hand or a pointer. */
  ray(centre: Spot, angle: number, from: number, to: number, style?: Style) {
    this.line(around(centre, from, angle), around(centre, to, angle), style);
  }

  /** `at` is the baseline's left end, middle or right end. `size` is the height of a letter. */
  text(content: string | number, at: Spot, { size = 0.034, align = 'left', ...style }: Text = {}) {
    const letters = [...String(content)];
    const cell = size / 6;
    const length = (letters.length * ADVANCE - (ADVANCE - 4)) * cell;
    const start = at[0] - { left: 0, centre: length / 2, right: length }[align];
    letters.forEach((letter, i) => {
      const glyph = polylines[letter];
      if (!glyph) throw new Error(`no glyph for "${letter}"`);
      for (const points of glyph) {
        this.path(
          points.map(([x, y]): Spot => [start + (i * ADVANCE + x) * cell, at[1] + y * cell]),
          style,
        );
      }
    });
  }
}

/** The point at a distance and an angle, clockwise from straight up. */
export const around = ([x, y]: Spot, radius: number, angle: number): Spot => [
  x + Math.sin(angle) * radius,
  y + Math.cos(angle) * radius,
];
