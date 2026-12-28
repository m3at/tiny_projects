import { fromAxisAngle } from './quat.ts';
import { add, addScaled, negate, scale, transformQuat, type Vec3 } from './vec3.ts';

/** Where the axes and the origin of one space are in another. */
export type Affine = [x: Vec3, y: Vec3, z: Vec3, origin: Vec3];

const turned = ([x, y, z]: Affine, v: Vec3) =>
  addScaled(addScaled(scale(x, v[0]), y, v[1]), z, v[2]);

export const transform = (m: Affine, point: Vec3) => add(turned(m, point), m[3]);

/** The transform `b`, followed by `a`. */
export const multiply = (a: Affine, [x, y, z, origin]: Affine): Affine => [
  turned(a, x),
  turned(a, y),
  turned(a, z),
  transform(a, origin),
];

/** `axis` has unit length. */
export function rotationAbout(pivot: Vec3, axis: Vec3, angle: number): Affine {
  const turn = fromAxisAngle(axis, angle);
  const at = (v: Vec3) => transformQuat(v, turn);
  return [at([1, 0, 0]), at([0, 1, 0]), at([0, 0, 1]), add(pivot, at(negate(pivot)))];
}

/** The columns of a `mat4x4f`. */
export const columns = (m: Affine) => m.flatMap((axis, i) => [...axis, i === 3 ? 1 : 0]);
