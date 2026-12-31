import { cross, normalize, type Vec3 } from '../linear/vec3.ts';

/** Three columns that turn, and one that moves, of three numbers each. */
export type Matrix = readonly [
  ...[number, number, number],
  ...[number, number, number],
  ...[number, number, number],
  ...[number, number, number],
];

export const apply = (m: Matrix, [x, y, z]: Readonly<Vec3>): Vec3 => [
  m[0] * x + m[3] * y + m[6] * z + m[9],
  m[1] * x + m[4] * y + m[7] * z + m[10],
  m[2] * x + m[5] * y + m[8] * z + m[11],
];

/** Does `b`, then `a`. */
export function multiply(a: Matrix, b: Matrix): Matrix {
  const column = (i: 0 | 3 | 6): Vec3 => {
    const [x, y, z] = apply(a, [b[i], b[i + 1] as number, b[i + 2] as number]);
    return [x - a[9], y - a[10], z - a[11]];
  };
  return [...column(0), ...column(3), ...column(6), ...apply(a, [b[9], b[10], b[11]])];
}

/** Turns about the axis x, y or z (0, 1, 2) by an angle in radians. */
export function turn(axis: 0 | 1 | 2, angle: number): Matrix {
  const [c, s] = [Math.cos(angle), Math.sin(angle)];
  if (axis === 0) return [1, 0, 0, 0, c, s, 0, -s, c, 0, 0, 0];
  if (axis === 1) return [c, 0, -s, 0, 1, 0, s, 0, c, 0, 0, 0];
  return [c, s, 0, -s, c, 0, 0, 0, 1, 0, 0, 0];
}

/** Turns about y, x and z in this order, and then moves. */
export const posed = (at: Readonly<Vec3>, [y, x, z]: Readonly<Vec3>): Matrix => {
  const [a, b, c, d, e, f, g, h, i] = multiply(multiply(turn(1, y), turn(0, x)), turn(2, z));
  return [a, b, c, d, e, f, g, h, i, ...(at as Vec3)];
};

/** On the way from `a` to `b`, neither of which may be stretched. */
export function between(a: Matrix, b: Matrix, t: number): Matrix {
  const mix = (i: number) =>
    [0, 1, 2].map((k) => {
      const [p, q] = [a[i + k] as number, b[i + k] as number];
      return p + (q - p) * t;
    }) as Vec3;
  const x = normalize(mix(0));
  const y = mix(3);
  const z = normalize(cross(x, y));
  return [...x, ...cross(z, x), ...z, ...mix(9)];
}
