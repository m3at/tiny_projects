import { clamp, lerp as mix } from '../math.ts';
import type { Quat } from './quat.ts';

export type Vec3 = [x: number, y: number, z: number];
type Input = Readonly<Vec3>;

/** a + b s */
export const addScaled = (a: Input, b: Input, s: number): Vec3 => [
  a[0] + b[0] * s,
  a[1] + b[1] * s,
  a[2] + b[2] * s,
];
export const add = (a: Input, b: Input) => addScaled(a, b, 1);
export const subtract = (a: Input, b: Input) => addScaled(a, b, -1);
export const scale = (v: Input, s: number): Vec3 => [v[0] * s, v[1] * s, v[2] * s];
export const negate = (v: Input) => scale(v, -1);
export const lerp = (a: Input, b: Input, t: number): Vec3 => [
  mix(a[0], b[0], t),
  mix(a[1], b[1], t),
  mix(a[2], b[2], t),
];

export const dot = (a: Input, b: Input) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Input, b: Input): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

export const length = (v: Input) => Math.sqrt(dot(v, v));
export const distance = (a: Input, b: Input) => length(subtract(a, b));
/** Of nothing, that is nothing. */
export const normalize = (v: Input) => scale(v, 1 / (length(v) || 1));
/** In radians. */
export const angle = (a: Input, b: Input) =>
  Math.acos(clamp(dot(normalize(a), normalize(b)), -1, 1));

/** Turned by a unit quaternion. */
export function transformQuat(v: Input, [x, y, z, w]: Quat): Vec3 {
  const twice = scale(cross([x, y, z], v), 2);
  return add(addScaled(v, twice, w), cross([x, y, z], twice));
}
