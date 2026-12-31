import { readdirSync, readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { expect, test } from 'vitest';
import { decode, STRIDE } from './asset.ts';
import surfaces from './surfaces.wgsl?raw';

/** A triangle, and a square that is there twice, as tools/blender/export.py wrote them. */
const FIXTURE =
  'H4sIAAAAAAAC/6WSS27bMBCGWdeANz1DU3CtBHpZUbJp72F4MZZomzAlqiRtNw3cHKHoNXzHpp2hTEPuAw1QSRTJX/PiN9Jjxh55B8ZZfj975C00gt9zZySP+E4YJyuBX7KIy7Y+r5Xeo/V1chNHMY70Jp5H3MrP6DrLUShxJOI6LlDe7oampTdV8CAMprFayRoTNdpJ3aKAa+tEh1mwKG1lLydFVmZ9pDK5SyLeatOAwg9xmh3IxQhofnGaYQlllFJhW7OEimpDIUm9FiLMsjhIvtA8DVslV2uHyjSP0twrSEB8QuW2jAoUDqRYB62nMpuFI4bxj/0cA5x5f9xCfQE8HwAvAvCh95l3cgp9wXuQc4B7pcDaIW7byfbPyPP4btrHIsYvJF6eUQ2Qx8i8uGSeoNVJ89UmeRz2gXoyLaIsvcCelKfu/S/46EUeUxwFjlvfKqyjASeMBEU5eSUMNLJCeDWYDU4L07N1slkgbETQ6I2gplIfVxoXGhy+l1oq6oFwQDOBJCsDtQSnyVNB0+G0ArsR5NFB5yMqAUvKhD/JGuf9Wjrh91BpamNo71JpbcKm06YSCnyflWhJ2tNBqMK+klpUdAC0Utb/g17toBX9vJPtitL051yDItl2mkqzGx+4NrDvrSoDD76YpVa1P/4CnDvllUbw+YE9f2fsmeH19ISDFqPRSXmF87dn9pVNxhP2hrEfpL+7Yuz9F8bw+cDYW3Z5kS9ZhaCMXeFNT//1NTsej+xvV/Cb4I0PpvAD8/yWKMQbj/rlT1/lvfw7BQAA';

const unzip = (data: Buffer) => {
  const plain = gunzipSync(data);
  return decode(plain.buffer.slice(plain.byteOffset, plain.byteOffset + plain.byteLength));
};
const ASSETS = new URL('../../assets/things/', import.meta.url);

test('a file keeps its shapes, normals and light', () => {
  const { parts } = unzip(Buffer.from(FIXTURE, 'base64'));
  const [tri, quad] = parts;
  if (!tri || !quad) throw new Error('parts are missing');
  expect([tri.vertices, tri.indices, quad.vertices, quad.indices]).toEqual([3, 3, 4, 6]);
  expect([...quad.indexData]).toEqual([0, 1, 2, 0, 2, 3]);
  expect(quad.instances[1]?.slice(9)).toEqual([5, 6, 7]);
  expect([quad.layer, quad.motion]).toEqual(['glass', 'spin']);

  const words = new Uint16Array(tri.vertexData);
  const signed = new Int16Array(tri.vertexData);
  const bytes = new Uint8Array(tri.vertexData);
  const corner = (i: number) =>
    tri.low.map(
      (low, k) => low + ((words[(i * STRIDE) / 2 + k] ?? 0) / 65535) * (tri.size[k] ?? 0),
    );
  // Highest numbers of 16 bits come back without a sign.
  expect([0, 1, 2].map((i) => corner(i).map((x) => Math.round(x * 100) / 100))).toEqual([
    [-1, 0, 2],
    [3, 0, 2],
    [-1, 8, 2],
  ]);
  // Octahedral: x and z over the sum of all three.
  const third = (2 * STRIDE) / 2 + 4;
  expect((signed[third] ?? 0) / 32767).toBeCloseTo(0.6 / 1.4, 2);
  expect((signed[third + 1] ?? 0) / 32767).toBeCloseTo(-0.8 / 1.4, 2);
  // Square roots of light; that of lamps goes up to 4.
  expect([...bytes.subarray(16, 20)]).toEqual([255, 255, expect.closeTo(128, -1), 255]);
});

test('shaders know the materials of all files in the same order', () => {
  const constants = [...surfaces.matchAll(/const ([A-Z_]+) = (\d+)u;/g)].map(
    ([, name = '', id]) => [Number(id), name.toLowerCase().replace('_', '')] as const,
  );
  for (const file of readdirSync(ASSETS).filter((name) => name.endsWith('.bin'))) {
    const { materials } = unzip(readFileSync(new URL(file, ASSETS)));
    expect(constants.length, file).toBe(materials.length);
    for (const [id, name] of constants) {
      expect(name.startsWith(materials[id] ?? '?'), `${file}: ${id} is ${name}`).toBe(true);
    }
  }
});
