import { readFileSync } from 'node:fs';
import { describe, expect, test } from 'vitest';
import * as affine from '../linear/affine.ts';
import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { buildJet } from './aircraft-jet.ts';
import { deflect, interpolate, VERTEX_FLOATS } from './aircraft-mesh.ts';
import { buildPropeller } from './aircraft-propeller.ts';
import { buildScooper } from './aircraft-scooper.ts';
import { buildSeaplane } from './aircraft-seaplane.ts';

const shader = readFileSync(new URL('../shaders/airframe.wgsl', import.meta.url), 'utf8');
const capacity = (field: string) =>
  Number(shader.match(new RegExp(`${field}: array<\\w+, (\\d+)>`))?.[1]);

describe.each([
  ['propeller', buildPropeller()],
  ['seaplane', buildSeaplane()],
  ['scooper', buildScooper()],
  ['jet', buildJet()],
])('%s aircraft', (_, mesh) => {
  const vertex = (i: number) =>
    mesh.vertices.subarray(i * VERTEX_FLOATS, (i + 1) * VERTEX_FLOATS) as Float32Array;

  test('has closed surfaces', () => {
    const open = new Map<string, number>();
    const key = (i: number) =>
      Array.from(vertex(i).subarray(0, 3), (v) => Math.round(v * 1e4)).join();
    for (let t = 0; t < mesh.indices.length; t += 3) {
      const corners = Array.from(mesh.indices.subarray(t, t + 3), key) as [string, string, string];
      corners.forEach((from, i) => {
        const to = corners[(i + 1) % 3] as string;
        const [edge, way] = from < to ? [`${from}|${to}`, 1] : [`${to}|${from}`, -1];
        if (from !== to) open.set(edge, (open.get(edge) ?? 0) + way);
      });
    }
    expect([...open].filter(([, count]) => count !== 0)).toEqual([]);
  });

  test('has normals on the front side of every face', () => {
    for (let t = 0; t < mesh.indices.length; t += 3) {
      const [a, b, c] = Array.from(mesh.indices.subarray(t, t + 3), vertex) as [
        Float32Array,
        Float32Array,
        Float32Array,
      ];
      const part = (v: Float32Array, from: number) =>
        Array.from(v.subarray(from, from + 3)) as Vec3;
      const origin = part(a, 0);
      const face = vec3.cross(vec3.subtract(part(b, 0), origin), vec3.subtract(part(c, 0), origin));
      for (const normal of [a, b, c].map((v) => part(v, 3))) {
        expect(vec3.dot(normal, face)).toBeGreaterThan(-1e-9);
        expect(vec3.length(normal)).toBeCloseTo(1, 5);
      }
    }
  });

  test('fits the arrays in the shader', () => {
    expect(mesh.hinges.length + 1).toBeLessThanOrEqual(capacity('parts'));
    expect(mesh.casters.length).toBeLessThanOrEqual(capacity('casters'));
    expect(mesh.hulls.length).toBeLessThanOrEqual(capacity('hulls'));
  });

  test('moves its trailing edges like the stick', () => {
    const motion = (controls: { pitch?: number; roll?: number; yaw?: number }) =>
      mesh.hinges.map((hinge) => {
        const edge = vec3.add(hinge.pivot, [0, 0, 0.5]);
        const matrix = deflect(hinge, {
          pitch: 0,
          roll: 0,
          yaw: 0,
          doors: 0,
          probes: 0,
          ...controls,
        });
        const [x = 0, y = 0] = vec3.subtract(affine.transform(matrix, edge), edge);
        return { side: Math.sign(hinge.pivot[0]), x, y };
      });
    const vertical = motion({ pitch: 1 }).map(({ y }) => y);
    expect(Math.max(...vertical)).toBeGreaterThan(0.05);
    expect(Math.min(...vertical)).toBeGreaterThan(-1e-6);
    for (const { side, y } of motion({ roll: 1 })) expect(side * y).toBeGreaterThan(-1e-6);
    const sideways = motion({ yaw: 1 }).map(({ x }) => x);
    expect(Math.max(...sideways)).toBeGreaterThan(0.05);
  });
});

test('interpolation passes through its rows without overshooting', () => {
  const rows = [
    [0, 1],
    [1, 1],
    [2, 5],
    [4, 5],
  ];
  for (const [at = 0, value] of rows) expect(interpolate(rows, at)[1]).toBeCloseTo(value ?? 0);
  for (let at = 0; at <= 4; at += 0.1) {
    const [, value = 0] = interpolate(rows, at);
    expect(value).toBeGreaterThanOrEqual(1 - 1e-9);
    expect(value).toBeLessThanOrEqual(5 + 1e-9);
  }
});
