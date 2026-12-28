import { expect, test } from 'vitest';
import * as affine from './affine.ts';
import * as quat from './quat.ts';
import * as vec3 from './vec3.ts';

const UP: vec3.Vec3 = [0, 1, 0];
const expectNear = (a: vec3.Vec3, b: vec3.Vec3) => expect(vec3.distance(a, b)).toBeLessThan(1e-12);

test('turns are right-handed, and the second factor comes first', () => {
  const left = quat.fromAxisAngle(UP, Math.PI / 2);
  const raise = quat.fromAxisAngle([1, 0, 0], Math.PI / 2);
  expectNear(vec3.transformQuat([0, 0, -1], left), [-1, 0, 0]);
  expectNear(vec3.transformQuat([0, 0, -1], quat.multiply(left, raise)), UP);
});

test('attitudes point the nose along the compass and up, and lift the right side', () => {
  const [yaw, raise, roll] = [
    quat.fromAxisAngle(UP, -1),
    quat.fromAxisAngle([1, 0, 0], 0.3),
    quat.fromAxisAngle([0, 0, 1], 0.2),
  ];
  const expected = quat.multiply(quat.multiply(yaw, raise), roll);
  quat.fromAttitude(1, 0.3, 0.2).forEach((q, k) => {
    expect(q).toBeCloseTo(expected[k] ?? NaN, 12);
  });
  const nose = vec3.transformQuat([0, 0, -1], quat.fromAttitude(1, 0.3));
  const level = Math.cos(0.3);
  expectNear(nose, [Math.sin(1) * level, Math.sin(0.3), -Math.cos(1) * level]);
  expect(vec3.transformQuat([1, 0, 0], quat.fromAttitude(2, 0, 0.2))[1]).toBeCloseTo(Math.sin(0.2));
});

test('a hinge leaves its pivot in place, wherever the whole is moved', () => {
  const pivot: vec3.Vec3 = [3, 1, 2];
  const hinge = affine.rotationAbout(pivot, UP, Math.PI / 2);
  expectNear(affine.transform(hinge, pivot), pivot);
  expectNear(affine.transform(hinge, [4, 1, 2]), [3, 1, 1]);
  const moved = affine.multiply([[1, 0, 0], UP, [0, 0, 1], [10, 0, 0]], hinge);
  expectNear(affine.transform(moved, pivot), [13, 1, 2]);
});
