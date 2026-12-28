import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { clamp, lerp } from '../math.ts';
import { ellipsoid, hoop, MeshBuilder, refine, VERTEX_FLOATS } from './aircraft-mesh.ts';

/** What things in the world are made of, as understood by world.wgsl. */
export const Substance = {
  Bark: 0,
  Frond: 1,
  Leaf: 2,
  Wall: 3,
  Roof: 4,
  Timber: 5,
  Paint: 6,
  Plaster: 7,
  Sail: 8,
  Rig: 9,
  Lamp: 10,
  Feather: 11,
  Hide: 12,
  Track: 13,
  Foam: 14,
  Tower: 15,
  Shade: 16,
} as const;

/** Bytes per vertex: position, then normal and flex, then uv, occlusion and substance as bytes. */
export const WORLD_VERTEX = 20;

/** Models with their coarser versions, in metres. +y is up, and -z is ahead. */
export const MODELS = {
  palm: [() => palm(16, 5, 5), () => palm(12, 2, 2), () => palm(8, 1, 1)],
  tree: [
    () => broadleaf(8, 7),
    () => broadleaf(6, 7),
    () => broadleaf(4, 4),
    () => broadleaf(4, 2),
  ],
  house: [() => house([7, 9.5, 2.7], 2.5, true), () => house([7, 9.5, 2.7], 2.5, false)],
  longhouse: [() => house([6, 15, 2.6], 2.3, true), () => house([6, 15, 2.6], 2.3, false)],
  hut: [hut],
  church: [church],
  jetty: [jetty],
  lighthouse: [lighthouse],
  dinghy: [dinghy],
  trawler: [trawler],
  sloop: [() => sloop(true)],
  yacht: [() => sloop(false)],
  freighter: [freighter],
  tallship: [tallShip],
  track: [track],
  wake: [wake],
  gull: [() => bird(0.7, 0.17, 0.05)],
  frigatebird: [() => bird(1.1, 0.2, 0.22)],
  whale: [whale],
  dolphin: [dolphin],
  shade: [shade],
} satisfies Record<string, (() => WorldMesh)[]>;
export type Model = keyof typeof MODELS;

/** `flex` is how far a vertex gives way to the wind, or for bark and rigging its radius. */
type Shape = {
  flex?: (p: Vec3) => number;
  occlusion?: (p: Vec3) => number;
  /** Overrides the direction that leaves face. */
  facing?: (p: Vec3) => Vec3;
};
export type WorldMesh = { vertices: ArrayBuffer; indices: Uint32Array<ArrayBuffer> };

/** Deterministic variation from part to part. */
const scatter = (i: number) => {
  const s = Math.sin(i * 127.1 + 3.7) * 43758.5453;
  return s - Math.floor(s);
};
const range = (n: number) => Array.from({ length: n }, (_, i) => i);

function finish(builder: MeshBuilder, { flex, occlusion, facing }: Shape = {}): WorldMesh {
  const { vertices, indices: corners } = builder.finish();
  const count = vertices.length / VERTEX_FLOATS;
  const buffer = new ArrayBuffer(count * WORLD_VERTEX);
  const view = new DataView(buffer);
  const unorm = (x: number) => Math.round(clamp(x) * 255);
  for (let i = 0; i < count; i++) {
    const [x = 0, y = 0, z = 0, nx = 0, ny = 0, nz = 0, u = 0, v = 0, substance = 0, part = 0] =
      vertices.subarray(i * VERTEX_FLOATS, (i + 1) * VERTEX_FLOATS);
    const at = i * WORLD_VERTEX;
    [x, y, z].forEach((value, k) => {
      view.setFloat32(at + k * 4, value, true);
    });
    const normal =
      (substance === Substance.Leaf || substance === Substance.Frond) && facing
        ? facing([x, y, z])
        : [nx, ny, nz];
    const bends = substance !== Substance.Bark && substance !== Substance.Rig;
    [...normal, bends ? (flex?.([x, y, z]) ?? 0) : part].forEach((value, k) => {
      view.setInt8(at + 12 + k, Math.round(clamp(value, -1, 1) * 127));
    });
    // Foliage is textured by where it stands, which lets the seams of a billow close.
    const uv = substance === Substance.Leaf ? [0, 0] : [u, v];
    [...uv, occlusion?.([x, y, z]) ?? 1].forEach((value, k) => {
      view.setUint8(at + 16 + k, unorm(value));
    });
    view.setUint8(at + 19, substance);
  }
  // Corners that shading by "facing" has made equal are shared.
  const kept: number[] = [];
  const seen = new Map<string, number>();
  const renumbered = range(count).map((i) => {
    const key = new Uint8Array(buffer, i * WORLD_VERTEX, WORLD_VERTEX).join();
    const known = seen.get(key) ?? kept.push(i) - 1;
    seen.set(key, known);
    return known;
  });
  const bytes = new Uint8Array(kept.length * WORLD_VERTEX);
  kept.forEach((i, k) => {
    bytes.set(new Uint8Array(buffer, i * WORLD_VERTEX, WORLD_VERTEX), k * WORLD_VERTEX);
  });
  const indices = Uint32Array.from(
    range(corners.length / 3).flatMap((i) => {
      const [p = 0, q = 0, r = 0] = [0, 1, 2].map((k) => renumbered[corners[i * 3 + k] ?? 0]);
      return p === q || q === r || r === p ? [] : [p, q, r];
    }),
  );
  return { vertices: bytes.buffer, indices };
}

/** A pole along a path of [x, y, z, radius], never drawn thinner than a pixel. */
function pole(b: MeshBuilder, path: number[][], sides: number, substance: number = Substance.Rig) {
  const [first = [], last = []] = [path[0], path.at(-1)];
  const [dx = 0, dy = 0, dz = 0] = [0, 1, 2].map((k) => (last[k] ?? 0) - (first[k] ?? 0));
  const length = Math.hypot(dx, dy, dz);
  // Any two directions across it.
  const upright = Math.abs(dy) > 0.7 * length;
  const across = upright ? [1, 0, 0] : [0, 1, 0];
  const other = upright ? [0, 0, 1] : [dz / length, 0, -dx / length];
  for (let i = 0; i + 1 < path.length; i++) {
    const rings = [path[i] as number[], path[i + 1] as number[]].map(
      ([x = 0, y = 0, z = 0, r = 0]) => ({
        points: range(sides).map((c): Vec3 => {
          const a = (c / sides) * 2 * Math.PI;
          const [p, q] = [Math.cos(a) * r, Math.sin(a) * r];
          return [0, 1, 2].map(
            (k) => ([x, y, z][k] ?? 0) + p * (across[k] ?? 0) + q * (other[k] ?? 0),
          ) as Vec3;
        }),
      }),
    );
    b.loft(rings, substance, path[i]?.[3]);
  }
}

function palm(fronds: number, segments: number, trunk: number): WorldMesh {
  const b = new MeshBuilder();
  const height = 10.5;
  const bend = (s: number) => 1.9 * s ** 1.8;
  const path = range(trunk + 1).map((i) => {
    const s = i / trunk;
    return [
      bend(s),
      s * height - (i === 0 ? 1.5 : 0),
      0,
      lerp(0.24, 0.14, s) + (i === 0 ? 0.12 : 0),
    ];
  });
  pole(b, path, trunk > 3 ? 5 : 3, Substance.Bark);
  const crown: Vec3 = [bend(1), height, 0];
  for (let i = 0; i < fronds; i++) {
    const age = (i + 0.5) / fronds;
    const heading = i * 2.39996 + scatter(i) * 0.5;
    const [hx, hz] = [Math.cos(heading), Math.sin(heading)];
    const length = lerp(3.4, 5.2, Math.min(age * 2, 1)) * lerp(0.9, 1.1, scatter(i + 40));
    let elevation = lerp(1.35, -0.35, age);
    const droop = lerp(1.3, 1.9, scatter(i + 80));
    const p: Vec3 = [...crown];
    const rows: Vec3[][] = [];
    const uv: [number, number][][] = [];
    for (let j = 0; j <= segments; j++) {
      const s = j / segments;
      // What has no middle row is as wide throughout as others are on average.
      const taper = segments > 1 ? Math.sin(Math.PI * (0.1 + 0.84 * s)) ** 0.8 : 0.75;
      const width = (0.42 + 3.2 / fronds) * taper;
      const out = Math.cos(elevation);
      // Leaflets hang from both sides of the midrib.
      const hang = width * 0.7;
      const edge = (side: number): Vec3 => [
        p[0] - hz * side * width + hx * hang * Math.sin(elevation),
        p[1] - hang * out,
        p[2] + hx * side * width + hz * hang * Math.sin(elevation),
      ];
      rows.push([edge(-1), [...p], edge(1)]);
      uv.push([
        [s, 0],
        [s, 0.5],
        [s, 1],
      ]);
      const step = length / segments;
      elevation -= droop / segments;
      p[0] += hx * step * Math.cos(elevation);
      p[1] += step * Math.sin(elevation);
      p[2] += hz * step * Math.cos(elevation);
    }
    b.sheet(rows, uv, Substance.Frond);
  }
  const away = (p: Vec3) => Math.hypot(p[0] - crown[0], p[1] - crown[1], p[2]);
  return finish(b, {
    // From afar the halves of a frond are not told apart.
    facing:
      trunk < 6
        ? (p) => {
            return vec3.normalize([p[0] - crown[0], 3, p[2]]);
          }
        : undefined,
    flex: (p) => away(p) / 6,
    occlusion: (p) => (p[1] < height - 3 ? 1 : 0.35 + 0.2 * away(p)),
  });
}

/** Crown of an old tree above the forest: a few flattened billows on spreading limbs. */
function broadleaf(columns: number, billows: number): WorldMesh {
  const b = new MeshBuilder();
  const top = 11;
  pole(
    b,
    [
      [0, -2, 0, 0.5],
      [0.3, 6, 0.1, 0.32],
      [0, 9, 0, 0.2],
    ],
    columns > 6 ? 5 : 3,
    Substance.Bark,
  );
  const centres: [Vec3, number][] = [];
  for (let i = 0; i < billows; i++) {
    const spread = i === 0 ? 0 : 3.6;
    const angle = i * 2.39996;
    const size = (i === 0 ? 3.4 : lerp(2.1, 3.1, scatter(i))) * (billows < 3 ? 1.35 : 1);
    const centre: Vec3 = [
      Math.cos(angle) * spread,
      top - (i === 0 ? 0 : lerp(0.6, 2.6, scatter(i + 9))),
      Math.sin(angle) * spread,
    ];
    centres.push([centre, size]);
    if (columns > 6 && i > 0) {
      pole(
        b,
        [
          [0, 5.5, 0, 0.2],
          [...centre, 0.08],
        ],
        3,
        Substance.Bark,
      );
    }
    const rings = ellipsoid(centre, [size, size * 0.66, size], columns);
    for (const [r, ring] of rings.entries()) {
      const pole = r === 0 || r === rings.length - 1;
      ring.points = ring.points.map((_, c) => {
        // The seam, and all of a pole, are one point.
        const corner = pole ? 0 : c % columns;
        const p = ring.points[corner] as Vec3;
        const swell = 1 + 0.3 * (scatter(i * 57 + r * 11 + corner) - 0.5);
        return p.map((v, k) => (centre[k] ?? 0) + (v - (centre[k] ?? 0)) * swell) as Vec3;
      });
    }
    b.loft(rings, Substance.Leaf);
  }
  return finish(b, {
    facing: (p) => {
      const [centre] = centres.reduce((a, c) =>
        vec3.distance(p, a[0]) / a[1] < vec3.distance(p, c[0]) / c[1] ? a : c,
      );
      const [x, y, z] = vec3.subtract(p, centre);
      return vec3.normalize([x, 1.5 * y, z]);
    },
    flex: (p) => 0.05 * Math.max(p[1] - 5, 0) * 0.5,
    occlusion: (p) => lerp(billows < 3 ? 0.6 : 0.35, 1, (p[1] - (top - 4)) / 5.5),
  });
}

type Room = [width: number, length: number, height: number];

/** Walls with a gabled roof whose ridge runs along z. */
function gable(b: MeshBuilder, [w, l, h]: Room, rise: number, [x, y, z]: Vec3, wall: number) {
  const [half, end] = [w / 2, l / 2];
  const section = (at: number) => ({
    points: [
      [x - half, y - 2.5, z + at],
      [x + half, y - 2.5, z + at],
      [x + half, y + h, z + at],
      [x, y + h + rise, z + at],
      [x - half, y + h, z + at],
    ] as Vec3[],
  });
  b.loft([section(-end), section(end)], wall);
  const [eave, verge, thick] = [0.7, 0.55, 0.16];
  const slope = rise / half;
  for (const side of [-1, 1]) {
    const slab = (at: number) => ({
      points: [
        [x, y + h + rise + 0.02, z + at],
        [x + side * (half + eave), y + h - slope * eave + 0.02, z + at],
        [x + side * (half + eave), y + h - slope * eave + thick, z + at],
        [x, y + h + rise + thick + 0.05, z + at],
      ] as Vec3[],
    });
    b.loft([slab(-end - verge), slab(end + verge)], Substance.Roof);
  }
}

function house([w, l, h]: Room, rise: number, porch: boolean): WorldMesh {
  const b = new MeshBuilder();
  gable(b, [w, l, h], rise, [0, 0.5, 0], Substance.Wall);
  if (porch) {
    // A veranda along one side, under a flatter roof.
    const [near, far] = [w / 2, w / 2 + 2.4];
    const deck = (z: number) => ({
      points: [
        [near, 0.3, z],
        [far, 0.3, z],
        [far, 0.45, z],
        [near, 0.45, z],
      ] as Vec3[],
    });
    b.loft([deck(-l / 2), deck(l / 2)], Substance.Timber);
    const cover = (z: number) => ({
      points: [
        [near + 0.2, 3.02, z],
        [far + 0.4, 2.45, z],
        [far + 0.4, 2.57, z],
        [near + 0.2, 3.16, z],
      ] as Vec3[],
    });
    b.loft([cover(-l / 2 - 0.3), cover(l / 2 + 0.3)], Substance.Roof);
    for (let i = 0; i < 4; i++) {
      const z = lerp(-l / 2 + 0.2, l / 2 - 0.2, i / 3);
      pole(
        b,
        [
          [far, -2, z, 0.08],
          [far, 2.6, z, 0.08],
        ],
        4,
      );
    }
  }
  return finish(b, { occlusion: (p) => lerp(0.55, 1, p[1] / 2) });
}

/** Thatched, with a steep hipped roof that hangs low over the walls. */
function hut(): WorldMesh {
  const b = new MeshBuilder();
  b.box({ low: [-2.6, -2, -3.4], high: [2.6, 2.2, 3.4] }, Substance.Timber);
  const eaves = (y: number, x: number, z: number) => ({
    points: [
      [-x, y, -z],
      [x, y, -z],
      [x, y, z],
      [-x, y, z],
    ] as Vec3[],
  });
  b.loft([eaves(1.7, 3.5, 4.3), eaves(3.3, 2.1, 3), eaves(5.4, 0.12, 1.5)], Substance.Bark, 0);
  return finish(b, { occlusion: (p) => lerp(0.45, 1, p[1] / 3) });
}

function church(): WorldMesh {
  const b = new MeshBuilder();
  gable(b, [9, 20, 5.2], 4.2, [0, 0.5, 0], Substance.Plaster);
  b.box({ low: [-2.6, -2, -13.2], high: [2.6, 12, -8.4] }, Substance.Plaster);
  b.box({ low: [-2.9, 12, -13.5], high: [2.9, 12.4, -8.1] }, Substance.Plaster);
  b.box({ low: [-1.9, 12.4, -12.5], high: [1.9, 15, -9.1] }, Substance.Plaster);
  const ring = (y: number, r: number) => ({
    points: [
      [-r, y, -10.8 - r],
      [r, y, -10.8 - r],
      [r, y, -10.8 + r],
      [-r, y, -10.8 + r],
    ] as Vec3[],
  });
  b.loft([ring(15, 2.15), ring(20.5, 0.05)], Substance.Roof);
  pole(
    b,
    [
      [0, 20.3, -10.8, 0.06],
      [0, 22, -10.8, 0.06],
    ],
    4,
  );
  pole(
    b,
    [
      [-0.5, 21.4, -10.8, 0.06],
      [0.5, 21.4, -10.8, 0.06],
    ],
    4,
  );
  return finish(b, { occlusion: (p) => lerp(0.6, 1, p[1] / 3) });
}

/** Twelve metres of it. */
function jetty(): WorldMesh {
  const b = new MeshBuilder();
  b.box({ low: [-1.5, 1.35, -6], high: [1.5, 1.55, 6] }, Substance.Timber);
  for (const z of [-4, 0, 4]) {
    for (const x of [-1.4, 1.4])
      pole(
        b,
        [
          [x, -4, z, 0.14],
          [x, 2.1, z, 0.14],
        ],
        5,
        Substance.Bark,
      );
  }
  return finish(b);
}

function lighthouse(): WorldMesh {
  const b = new MeshBuilder();
  const drum = (y: number, r: number) => ({
    points: range(16).map((i): Vec3 => {
      const a = (i / 16) * 2 * Math.PI;
      return [r * Math.cos(a), y, r * Math.sin(a)];
    }),
  });
  b.loft([drum(-3, 3.2), drum(0, 3.1), drum(8, 2.5), drum(19, 2)], Substance.Tower);
  b.loft([drum(18.4, 2), drum(19, 3), drum(19.3, 3)], Substance.Timber);
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * 2 * Math.PI;
    const [x, z] = [2.8 * Math.cos(a), 2.8 * Math.sin(a)];
    pole(
      b,
      [
        [x, 19.3, z, 0.04],
        [x, 20.4, z, 0.04],
      ],
      3,
    );
  }
  b.loft([drum(19.3, 1.4), drum(22, 1.4)], Substance.Lamp);
  b.loft([drum(22, 1.75), drum(22.4, 1.6), drum(23.6, 0.1)], Substance.Paint);
  gable(b, [5, 7, 2.6], 1.8, [0, 0.2, 6], Substance.Plaster);
  return finish(b, { occlusion: (p) => lerp(0.6, 1, p[1] / 3) });
}

/** Sections of a hull through rows of [z, half beam, keel, sheer], closed by a deck. */
function hull(b: MeshBuilder, rows: number[][], columns = 10) {
  b.loft(
    refine(rows, 2).map(([z = 0, beam = 0, keel = 0, sheer = 0]) => ({
      points: range(columns + 1).map((i): Vec3 => {
        const a = (i / columns) * Math.PI;
        const across = Math.sign(Math.cos(a)) * Math.abs(Math.cos(a)) ** 0.65;
        return [beam * across, sheer - (sheer - keel) * Math.sin(a) ** 0.8, z];
      }),
      uv: range(columns + 1).map((i): [number, number] => [
        0,
        1 - Math.sin((i / columns) * Math.PI) ** 0.8,
      ]),
    })),
    Substance.Paint,
  );
}

function dinghy(): WorldMesh {
  const b = new MeshBuilder();
  hull(b, [
    [-3.2, 0.06, 0.25, 0.95],
    [-2, 0.65, -0.1, 0.75],
    [0.4, 1, -0.2, 0.6],
    [2.8, 0.75, -0.1, 0.65],
  ]);
  b.box({ low: [-0.9, 0.62, -0.4], high: [0.9, 0.72, 0] }, Substance.Timber);
  b.box({ low: [-0.25, 0.3, 2.7], high: [0.25, 1.1, 3.1] }, Substance.Bark);
  return finish(b);
}

function trawler(): WorldMesh {
  const b = new MeshBuilder();
  hull(b, [
    [-7, 0.1, 0.4, 2.9],
    [-5, 1.6, -0.5, 2.2],
    [0, 2.3, -0.8, 1.5],
    [5.8, 2, -0.5, 1.6],
  ]);
  b.box({ low: [-1.3, 1.4, -2.6], high: [1.3, 3.9, 0.4] }, Substance.Plaster);
  b.box({ low: [-1.6, 3.9, -3], high: [1.6, 4.05, 0.8] }, Substance.Roof);
  pole(
    b,
    [
      [0, 1.4, 1.2, 0.1],
      [0, 8.2, 1.2, 0.06],
    ],
    5,
  );
  pole(
    b,
    [
      [0, 2, 1.3, 0.07],
      [0, 6.2, 5.4, 0.05],
    ],
    4,
  );
  for (const side of [-1, 1]) {
    pole(
      b,
      [
        [side * 1.6, 1.6, 0.8, 0.06],
        [side * 4.4, 7.4, 0.8, 0.04],
      ],
      4,
    );
  }
  b.box({ low: [-1, 1.5, 3], high: [1, 2.1, 4.6] }, Substance.Timber);
  return finish(b);
}

/** A curved triangle or quadrilateral of cloth between two edges, bulging to `belly` metres. */
function sail(
  b: MeshBuilder,
  [a0, a1]: [Vec3, Vec3],
  [c0, c1]: [Vec3, Vec3],
  belly: Vec3,
  rows = 4,
) {
  const grid = range(rows + 1).map((r) => {
    const t = r / rows;
    const [from, to] = [vec3.lerp(a0, a1, t), vec3.lerp(c0, c1, t)];
    return range(5).map((c) => {
      const s = c / 4;
      const bulge =
        Math.sin(Math.PI * s ** 0.8) * (0.35 + 0.65 * Math.sin(Math.PI * (0.15 + 0.7 * t)));
      return vec3.addScaled(vec3.lerp(from, to, s), belly, bulge);
    });
  });
  const uv = range(rows + 1).map((r) => range(5).map((c): [number, number] => [c / 4, r / rows]));
  b.sheet(grid, uv, Substance.Sail);
}

function sloop(sailing: boolean): WorldMesh {
  const b = new MeshBuilder();
  hull(b, [
    [-6, 0.08, 0.7, 1.35],
    [-3.5, 1.1, -0.2, 1.15],
    [0.5, 1.8, -0.5, 1],
    [5, 1.35, 0, 1.05],
  ]);
  b.box({ low: [-0.9, 1, -2.4], high: [0.9, 1.5, 1.6] }, Substance.Plaster);
  pole(
    b,
    [
      [0, 1, -1, 0.09],
      [0, 15, -0.8, 0.06],
    ],
    5,
  );
  pole(
    b,
    [
      [0, 2, -1, 0.06],
      [sailing ? 0.9 : 0, 2, 4.2, 0.06],
    ],
    4,
  );
  pole(
    b,
    [
      [0, 1.3, -5.9, 0.012],
      [0, 14.4, -0.9, 0.012],
    ],
    3,
  );
  pole(
    b,
    [
      [0, 1, 5, 0.012],
      [0, 15, -0.8, 0.012],
    ],
    3,
  );
  if (sailing) {
    sail(
      b,
      [
        [0, 2.1, -0.9],
        [0, 14.7, -0.8],
      ],
      [
        [0.9, 2.1, 4.1],
        [0.12, 14.7, -0.4],
      ],
      [0.75, 0, 0],
      6,
    );
    sail(
      b,
      [
        [0, 1.6, -5.7],
        [0, 13, -1.4],
      ],
      [
        [0.9, 1.9, -0.4],
        [0.1, 13, -1.2],
      ],
      [0.8, 0, 0],
      6,
    );
  } else {
    // The furled mainsail along the boom.
    pole(
      b,
      [
        [0, 2.2, -0.8, 0.16],
        [0, 2.2, 4, 0.1],
      ],
      5,
      Substance.Plaster,
    );
  }
  return finish(b);
}

function freighter(): WorldMesh {
  const b = new MeshBuilder();
  hull(
    b,
    [
      [-42, 0.3, 1.5, 8.5],
      [-34, 4.6, -2.5, 6.8],
      [-20, 7, -3.5, 5.4],
      [22, 7, -3.5, 5.2],
      [38, 5.6, -0.5, 6],
      [41, 4.6, 1.5, 6.2],
    ],
    14,
  );
  for (const [y, z0, z1, x] of [
    [5, 20, 35, 5.8],
    [7.8, 21, 33, 5.4],
    [10.4, 21.5, 31, 5],
    [13, 22, 28, 5.6],
  ] as const) {
    b.box({ low: [-x, y, z0], high: [x, y + 2.7, z1] }, Substance.Wall);
    b.box(
      { low: [-x - 0.4, y + 2.5, z0 - 0.6], high: [x + 0.4, y + 2.75, z1 + 1.2] },
      Substance.Plaster,
    );
  }
  b.box({ low: [-1.6, 13, 30.5], high: [1.6, 19, 34] }, Substance.Roof);
  for (const z of [-24, -11, 2, 13]) {
    b.box({ low: [-4.6, 5, z - 5.2], high: [4.6, 6.7, z + 5.2] }, Substance.Timber);
  }
  for (const z of [-17.5, 8]) {
    pole(
      b,
      [
        [0, 5, z, 0.55],
        [0, 19, z, 0.35],
      ],
      6,
    );
    pole(
      b,
      [
        [0, 7, z - 0.5, 0.25],
        [2.5, 16, z - 11, 0.18],
      ],
      4,
    );
    pole(
      b,
      [
        [0, 7, z + 0.5, 0.25],
        [-2.5, 16, z + 11, 0.18],
      ],
      4,
    );
  }
  pole(
    b,
    [
      [0, 15, 24, 0.2],
      [0, 24, 24, 0.1],
    ],
    5,
  );
  return finish(b);
}

/** A stretch of path that is laid over the ground, with room to overlap the next. */
function track(): WorldMesh {
  const b = new MeshBuilder();
  const rows = range(5).map((r) => [-1.4, 1.4].map((x): Vec3 => [x, 0, 7.5 - r * 3.75]));
  const uv = range(5).map((r) => [0, 1].map((u): [number, number] => [u, r / 4]));
  b.sheet(rows, uv, Substance.Track);
  return finish(b);
}

/** Water that a boat of length 1 has stirred, for painting foam on. */
function wake(): WorldMesh {
  const b = new MeshBuilder();
  const rows = range(9).map((r) => {
    const z = -0.6 + r * 0.8;
    return [-1, 1].map((side): Vec3 => [side * (0.25 + 0.4 * (z + 0.6)), 0, z]);
  });
  const uv = range(9).map((r) => [0, 1].map((u): [number, number] => [u, r / 8]));
  b.sheet(rows, uv, Substance.Foam);
  return finish(b);
}

/** Three masts under full sail. */
function tallShip(): WorldMesh {
  const b = new MeshBuilder();
  hull(
    b,
    [
      [-27, 0.2, 1.4, 6],
      [-21, 3, -1.8, 4.9],
      [-8, 5.2, -2.6, 3.9],
      [12, 5, -2.6, 4],
      [24, 3.4, 0.4, 5.6],
      [27, 2.7, 2.4, 6],
    ],
    14,
  );
  b.box({ low: [-1.8, 3.9, 6], high: [1.8, 5.8, 13] }, Substance.Timber);
  pole(
    b,
    [
      [0, 5.4, -25, 0.28],
      [0, 10, -39, 0.12],
    ],
    5,
  );
  for (const [z, height, crossed] of [
    [-15, 34, 5],
    [0, 38, 5],
    [15, 32, 4],
  ] as const) {
    pole(
      b,
      [
        [0, 3, z, 0.42],
        [0, height * 0.6, z + 0.5, 0.3],
        [0, height, z + 1, 0.12],
      ],
      6,
    );
    for (let i = 0; i < crossed; i++) {
      const yard = (level: number) => ({
        y: lerp(7, height - 1.5, (level / crossed) ** 0.92),
        half: lerp(9.6, 3.6, level / crossed) * (height / 38),
      });
      const [low, high] = [yard(i), yard(i + 1)];
      const at = z - 0.8;
      pole(
        b,
        [
          [-high.half, high.y, at, 0.14],
          [high.half, high.y, at, 0.14],
        ],
        4,
      );
      sail(
        b,
        [
          [-low.half * 1.02, low.y + 0.5, at],
          [-high.half * 0.95, high.y, at],
        ],
        [
          [low.half * 1.02, low.y + 0.5, at],
          [high.half * 0.95, high.y, at],
        ],
        [0, 0, -1.9],
      );
    }
    for (const side of [-1, 1]) {
      pole(
        b,
        [
          [side * 5, 4, z + 2.5, 0.05],
          [0, height * 0.62, z + 0.4, 0.05],
        ],
        3,
      );
    }
  }
  for (const [foot, head] of [
    [-38, 30],
    [-33.5, 25],
    [-29, 19],
  ] as const) {
    sail(
      b,
      [
        [0, 7.4 - (foot + 29) * 0.25, foot],
        [0, head, -17 - (30 - head) * 0.1],
      ],
      [
        [1.2, 7.5, foot + 10],
        [0.2, head, -16.6],
      ],
      [0.9, 0, 0],
    );
  }
  sail(
    b,
    [
      [0, 7, 15.8],
      [0, 21, 16],
    ],
    [
      [1.4, 7.5, 28],
      [1.2, 24, 24],
    ],
    [1.2, 0, 0],
  );
  return finish(b);
}

/** Wings are flat and level, for world.wgsl to beat. `fork` is how deeply the tail is cut, in metres. */
function bird(half: number, chord: number, fork: number): WorldMesh {
  const b = new MeshBuilder();
  const length = 0.62 * half;
  // Swept forward to the wrist and back to a pointed tip.
  const wing = (s: number) => {
    const lead =
      s < 0.42
        ? -0.45 * chord - s * 0.3 * half
        : -0.45 * chord - 0.126 * half + (s - 0.42) * 0.75 * half;
    return [lead, lead + chord * (s < 0.42 ? 1 : 1 - ((s - 0.42) / 0.58) ** 1.6 * 0.93)] as const;
  };
  for (const side of [-1, 1]) {
    const rows = [0, 0.2, 0.42, 0.62, 0.82, 1].map((s) => {
      const [lead, trail] = wing(s);
      return [lead, (lead + trail) / 2, trail].map((z): Vec3 => [side * s * half, 0.02 * half, z]);
    });
    const uv = [0, 0.2, 0.42, 0.62, 0.82, 1].map((s) =>
      [0, 0.5, 1].map((v): [number, number] => [s, v]),
    );
    b.sheet(rows, uv, Substance.Feather);
  }
  b.loft(ellipsoid([0, 0, 0], [0.1 * half, 0.11 * half, 0.75 * length], 6), Substance.Feather);
  const tail = 0.55 * length;
  b.sheet(
    [
      [
        [-0.05 * half, 0, tail],
        [0, 0, tail],
        [0.05 * half, 0, tail],
      ],
      [
        [-0.13 * half, 0, tail + 0.3 * half],
        [0, 0, tail + 0.3 * half - fork],
        [0.13 * half, 0, tail + 0.3 * half],
      ],
    ],
    range(2).map(() => range(3).map((): [number, number] => [0, 0])),
    Substance.Feather,
  );
  return finish(b);
}

/** Cross-sections of an animal through rows of [z, half width, top, bottom]. */
function body(b: MeshBuilder, rows: number[][], columns: number, detail: number) {
  b.loft(
    refine(rows, detail).map(([z = 0, wide = 0, top = 0, bottom = 0]) => {
      const { points } = hoop({ z, y: 0, width: wide, top, bottom: -bottom, power: 2 }, columns);
      // 0 along the belly and 1 along the back.
      const uv = points.map(([, y]): [number, number] => [(y - bottom) / (top - bottom), 0]);
      return { points, uv };
    }),
    Substance.Hide,
  );
}

/** A pair of flippers or flukes, through rows of [distance from the middle, y, front, back]. */
function fins(b: MeshBuilder, rows: number[][]) {
  for (const side of [-1, 1]) {
    b.sheet(
      rows.map(([x = 0, y = 0, front = 0, back = 0]) =>
        [front, (front + back) / 2, back].map((z): Vec3 => [side * x, y, z]),
      ),
      rows.map(() => range(3).map((): [number, number] => [1, 0])),
      Substance.Hide,
    );
  }
}

/** A humpback of fourteen metres. */
function whale(): WorldMesh {
  const b = new MeshBuilder();
  body(
    b,
    [
      [-7, 0.25, 0.2, -0.15],
      [-6, 1.05, 0.55, -0.75],
      [-3.4, 1.65, 1.1, -1.5],
      [-0.5, 1.7, 1.35, -1.6],
      [2.4, 1.05, 1.1, -0.95],
      [5, 0.38, 0.55, -0.45],
      [6.6, 0.16, 0.22, -0.2],
    ],
    14,
    2,
  );
  // The hump, the flippers and the fluke.
  b.loft(
    [
      hoop({ z: 1.1, y: 1.05, width: 0.12, top: 0.1, power: 2 }, 6),
      hoop({ z: 2, y: 1.15, width: 0.14, top: 0.42, power: 2 }, 6),
      hoop({ z: 2.7, y: 0.95, width: 0.05, top: 0.1, power: 2 }, 6),
    ].map(({ points }) => ({ points, uv: points.map((): [number, number] => [1, 0]) })),
    Substance.Hide,
  );
  fins(b, [
    [1.3, -0.7, -3.9, -2.8],
    [2.8, -1.1, -3.5, -2.5],
    [4.4, -1.3, -2.4, -1.9],
  ]);
  fins(b, [
    [0, 0.02, 5.9, 7.1],
    [0.9, 0.05, 6.2, 7.4],
    [1.8, 0.1, 6.8, 7.7],
    [2.5, 0.14, 7.6, 7.9],
  ]);
  return finish(b, { flex: ([, , z]) => Math.max(z, 0) / 8 });
}

function dolphin(): WorldMesh {
  const b = new MeshBuilder();
  body(
    b,
    [
      [-1.3, 0.04, 0.03, -0.05],
      [-1.08, 0.06, 0.05, -0.07],
      [-0.95, 0.13, 0.14, -0.12],
      [-0.4, 0.23, 0.24, -0.23],
      [0.2, 0.2, 0.22, -0.2],
      [0.8, 0.08, 0.11, -0.09],
      [1.15, 0.03, 0.05, -0.04],
    ],
    10,
    1,
  );
  b.sheet(
    [
      [
        [0, 0.2, -0.15],
        [0, 0.2, 0.05],
        [0, 0.18, 0.25],
      ],
      [
        [0, 0.36, 0.08],
        [0, 0.35, 0.16],
        [0, 0.33, 0.25],
      ],
      [
        [0, 0.46, 0.28],
        [0, 0.46, 0.3],
        [0, 0.45, 0.33],
      ],
    ],
    range(3).map(() => range(3).map((): [number, number] => [1, 0])),
    Substance.Hide,
  );
  fins(b, [
    [0.15, -0.12, -0.6, -0.4],
    [0.42, -0.24, -0.36, -0.28],
  ]);
  fins(b, [
    [0, 0, 1, 1.22],
    [0.18, 0, 1.12, 1.3],
    [0.34, 0, 1.3, 1.36],
  ]);
  return finish(b, { flex: ([, , z]) => Math.max(z, 0) / 1.4 });
}

/** The water above something of length 1 that swims below it. */
function shade(): WorldMesh {
  const b = new MeshBuilder();
  const side = [-1, 1];
  b.sheet(
    side.map((z) => side.map((x): Vec3 => [0.8 * x, 0, 0.8 * z])),
    side.map(() => side.map((): [number, number] => [0, 0])),
    Substance.Shade,
  );
  return finish(b);
}
