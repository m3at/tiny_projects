import { expect, test } from 'vitest';
import { shake } from './reflect.ts';

const code = `
struct Frame { time: f32, weather: f32 }
struct Unused { x: f32 }
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(3) var a: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> b: array<f32>;
@group(0) @binding(5) var unused: sampler;
const HALF = 0.5;
const SCALE = HALF * 2.0;
fn weather() -> f32 { return b[0]; }
fn helper() -> f32 { if (true) { return frame.weather; } return SCALE; }
@fragment fn main() -> @location(0) vec4f { return vec4f(helper(), textureLoad(a, vec2u(0), 0).rgb); }
@compute @workgroup_size(1) fn other() { b[0] = 1.0; } // mentions unused
`;
const declared = (source: string) =>
  [...source.matchAll(/^.*?\b(?:struct|const|fn|var(?:<[^>]*>)?) (\w+)/gm)].map((m) => m[1]);

test('keeps what an entry point reaches, and nothing else', () => {
  const main = shake(code, 'main');
  expect(declared(main.code)).toEqual(['Frame', 'frame', 'a', 'HALF', 'SCALE', 'helper', 'main']);
  expect(main.bindings).toEqual([
    { name: 'frame', binding: 0, type: '<uniform>Frame' },
    { name: 'a', binding: 3, type: 'texture_2d<f32>' },
  ]);
  const other = shake(code, 'other');
  expect(declared(other.code)).toEqual(['b', 'other']);
  expect(other.bindings).toEqual([
    { name: 'b', binding: 4, type: '<storage, read_write>array<f32>' },
  ]);
});
