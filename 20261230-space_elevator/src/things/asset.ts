/** Reads what tools/blender/export.py writes. */

import type { Matrix } from './matrix.ts';

type Stream = [offset: number, length: number, bytes: number];
export type Part = {
  name: string;
  vertices: number;
  indices: number;
  low: [number, number, number];
  size: [number, number, number];
  uv: [number, number, number];
  layer: string;
  motion: string;
  /** The largest number in the streams of those names. */
  steps: Record<'position' | 'uv' | 'normal', number>;
  streams: Record<'position' | 'surface' | 'normal' | 'uv' | 'light' | 'index', Stream>;
  /** Columns of matrices of 3 rows and 4 columns. */
  instances: Matrix[];
};

/** The largest numbers for light: of lamps, from below, from above, and for occlusion. */
const LIGHT_STEPS = [63, 63, 63, 15] as const;

/** Bytes per vertex: position and material, normal, uv, light. */
export const STRIDE = 20;
export const VERTEX: GPUVertexBufferLayout = {
  arrayStride: STRIDE,
  attributes: [
    { shaderLocation: 0, offset: 0, format: 'uint16x4' },
    { shaderLocation: 1, offset: 8, format: 'snorm16x2' },
    { shaderLocation: 2, offset: 12, format: 'unorm16x2' },
    { shaderLocation: 3, offset: 16, format: 'unorm8x4' },
  ],
};

/** Undoes differences, zigzag and the split into planes of bytes. Only normals can be below zero. */
function numbers(data: Uint8Array, [offset, length, bytes]: Stream, parts: number, signed = false) {
  const count = length / bytes;
  const each = count / parts;
  const out = new Int32Array(count);
  for (let part = 0; part < parts; part++) {
    let value = 0;
    for (let i = 0; i < each; i++) {
      const at = offset + part * each + i;
      let z = 0;
      for (let b = 0; b < bytes; b++) z |= (data[at + b * count] as number) << (8 * b);
      value += (z >>> 1) ^ -(z & 1);
      // Differences of 16 bits wrap around.
      if (bytes === 2) value = signed ? (value << 16) >> 16 : value & 0xffff;
      out[i * parts + part] = value;
    }
  }
  return out;
}

export async function loadAsset(url: string) {
  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error(`${url}: ${response.status}`);
  const plain = response.body.pipeThrough(new DecompressionStream('gzip'));
  return decode(await new Response(plain).arrayBuffer()).parts;
}

/** Vertices and indices of all parts of a file, once it is no longer compressed. */
export function decode(buffer: ArrayBuffer) {
  const start = 4 + new DataView(buffer).getUint32(0, true);
  const text = new TextDecoder().decode(new Uint8Array(buffer, 4, start - 4));
  const header = JSON.parse(text) as { parts: Part[]; materials: string[] };
  const data = new Uint8Array(buffer, start);
  const parts = header.parts.map((part) => {
    const { streams, steps } = part;
    const [toPosition, toUv] = [65535 / steps.position, 65535 / steps.uv];
    const vertices = new ArrayBuffer(part.vertices * STRIDE);
    const [words, bytes] = [new Uint16Array(vertices), new Uint8Array(vertices)];
    const signed = new Int16Array(vertices);
    const position = numbers(data, streams.position, 3);
    const surface = numbers(data, streams.surface, 2);
    const normal = numbers(data, streams.normal, 2, true);
    const uv = numbers(data, streams.uv, 2);
    const light = numbers(data, streams.light, 4);
    for (let i = 0; i < part.vertices; i++) {
      const w = (i * STRIDE) / 2;
      for (let k = 0; k < 3; k++)
        words[w + k] = Math.round((position[i * 3 + k] as number) * toPosition);
      words[w + 3] = (surface[i * 2] as number) | ((surface[i * 2 + 1] as number) << 8);
      for (let k = 0; k < 2; k++) {
        signed[w + 4 + k] = Math.round(((normal[i * 2 + k] as number) / steps.normal) * 32767);
        words[w + 6 + k] = Math.round((uv[i * 2 + k] as number) * toUv);
      }
      for (let k = 0; k < 4; k++) {
        const most = LIGHT_STEPS[k as 0 | 1 | 2 | 3];
        bytes[i * STRIDE + 16 + k] = Math.round(((light[i * 4 + k] as number) / most) * 255);
      }
    }
    const indices = new Uint32Array(numbers(data, streams.index, 1));
    return { ...part, vertexData: vertices, indexData: indices };
  });
  return { materials: header.materials, parts };
}
export type LoadedPart = ReturnType<typeof decode>['parts'][number];
