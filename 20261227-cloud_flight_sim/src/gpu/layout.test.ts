import { expect, test } from 'vitest';
import { uniformData } from './layout.ts';

const MODULE = `
const PAIRS = 2u;
struct Pair { at: vec3f, size: f32, on: u32, }
struct Uniforms {
  scale: f32, // Commented out: f32,
  offset: vec2f,
  axis: vec3f,
  time: f32,
  pairs: array<Pair, PAIRS>,
  tail: i32,
}
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
`;

test('fields lie where WGSL aligns them', () => {
  const { buffer, set } = uniformData(MODULE, 'uniforms');
  const [floats, integers] = [new Float32Array(buffer), new Int32Array(buffer)];
  set({ scale: 1, offset: [2, 3], axis: [4, 5, 6], time: 7, tail: -8 });
  set({ pairs: [{ size: 9 }, { at: [10, 11, 12], on: 13 }] });
  expect(buffer.byteLength).toBe(112);
  // A vec2f starts at a multiple of 8 bytes, and a vec3f at one of 16 that leaves room for an f32.
  expect([...floats.subarray(0, 8)]).toEqual([1, 0, 2, 3, 4, 5, 6, 7]);
  expect(floats[11]).toBe(9);
  expect([...floats.subarray(16, 19)]).toEqual([10, 11, 12]);
  expect(integers[20]).toBe(13);
  expect(integers[24]).toBe(-8);
});

test('mistakes are errors instead of zeros on the GPU', () => {
  expect(() => uniformData(MODULE, 'uniform')).toThrow('no uniform "uniform"');
  expect(() => uniformData(MODULE, 'uniforms').set({ scales: 1 })).toThrow('no field "scales"');
});
