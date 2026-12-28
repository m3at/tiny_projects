import { scale, type Vec3 } from './vec3.ts';

export type Quat = [x: number, y: number, z: number, w: number];

/** `axis` has unit length. */
export const fromAxisAngle = (axis: Readonly<Vec3>, angle: number): Quat => [
  ...scale(axis, Math.sin(angle / 2)),
  Math.cos(angle / 2),
];

/** The turn `b`, followed by `a`. */
export const multiply = ([ax, ay, az, aw]: Quat, [bx, by, bz, bw]: Quat): Quat => [
  ax * bw + aw * bx + ay * bz - az * by,
  ay * bw + aw * by + az * bx - ax * bz,
  az * bw + aw * bz + ax * by - ay * bx,
  aw * bw - ax * bx - ay * by - az * bz,
];

export function normalize(q: Quat) {
  const length = Math.hypot(...q);
  return q.map((value) => value / length) as Quat;
}

/** Heading as on a compass, then pitch and roll in radians: nose up, and right side up. */
export function fromAttitude(heading: number, pitch = 0, roll = 0): Quat {
  const [sy, cy] = [Math.sin(-heading / 2), Math.cos(-heading / 2)];
  const [sx, cx] = [Math.sin(pitch / 2), Math.cos(pitch / 2)];
  const [sz, cz] = [Math.sin(roll / 2), Math.cos(roll / 2)];
  return [
    cy * sx * cz + sy * cx * sz,
    sy * cx * cz - cy * sx * sz,
    cy * cx * sz - sy * sx * cz,
    cy * cx * cz + sy * sx * sz,
  ];
}
