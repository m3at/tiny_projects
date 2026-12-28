import {
  ComputeKernel,
  pipelinesReady,
  type RasterOptions,
  RasterPipeline,
  type Resources,
} from '../gpu/pass.ts';
import type { Profiler } from '../gpu/profiler.ts';
import type { Vec3 } from '../linear/vec3.ts';
import { glowShader, scatterShader, worldShader } from '../shaders/index.ts';
import { OVERLAY } from './aircraft.ts';
import { WORLD_WRAP } from './clipmap.ts';
import { islandsAround } from './islands.ts';

import {
  type Camera,
  DETAIL,
  FADE,
  type Glow,
  GlowKind,
  type Instance,
  Population,
} from './population.ts';
import type { Heights } from './survey.ts';
import { MODELS, type Model, WORLD_VERTEX, type WorldMesh } from './world-mesh.ts';

/** Bytes per instance; see instance.wgsl. */
const INSTANCE = 48;
/** Bytes per indirect draw. */
const DRAW = 20;
/** Tree models with the most instances that the grid in scatter.wgsl can yield of each, then those that cast
 * their shadows, for which the next coarser version is good enough. */
const PLANTED = [
  ['palm', 0, 3000],
  ['palm', 1, 9000],
  ['palm', 2, 14000],
  ['tree', 0, 3000],
  ['tree', 1, 9000],
  ['tree', 2, 9000],
  ['tree', 3, 14000],
  ['palm', 1, 3000],
  ['palm', 2, 9000],
  ['tree', 1, 3000],
  ['tree', 2, 9000],
] as const;
const BROADLEAVES = 3;
const SHADOWS = 7;
/**
 * Trees stand on a grid of `cell` metres, which divides WORLD_WRAP. Of the `rings` around the camera, which
 * are `size` cells wide, each has cells twice as wide as the last. One tile of cells is planted at once.
 */
const GRID = { cell: 10.24, size: 160, rings: 4, tile: 8 } as const;
const CLEARINGS = 4;
/** Marks, in place of a ring, a group of things to be set on the ground. */
const SETTLE = -1;
/** Most things that the CPU can place in one frame. */
const PROPS = 6000;
/** Most lights in one frame, and floats for each. */
const GLOWS = 1500;
const GLOW = 12;
/** Models that are painted onto the ground and the water. */
const DECALS: ReadonlySet<Model> = new Set(['track', 'wake', 'shade']);
/** Swimmers, whose shadows would be cast onto the water that hides them. */
const SWIMMERS: ReadonlySet<Model> = new Set(['whale', 'dolphin']);

type Mesh = { count: number; first: number; base: number };

const attributes = (
  first: number,
  formats: readonly (readonly [GPUVertexFormat, number])[],
): GPUVertexAttribute[] =>
  formats.map(([format, offset], i) => ({ shaderLocation: first + i, offset, format }));

const BUFFERS: GPUVertexBufferLayout[] = [
  {
    arrayStride: WORLD_VERTEX,
    attributes: attributes(0, [
      ['float32x3', 0],
      ['snorm8x4', 12],
      ['unorm8x4', 16],
    ]),
  },
  {
    arrayStride: INSTANCE,
    stepMode: 'instance',
    attributes: attributes(3, [
      ['float32x4', 0],
      ['float32x4', 16],
      ['unorm8x4', 32],
      ['unorm8x4', 36],
      ['float32', 40],
      ['float32', 44],
    ]),
  },
];

const firstInstance = PLANTED.map((_, i) =>
  PLANTED.slice(0, i).reduce((sum, [, , capacity]) => sum + capacity, 0),
);
const TREES = PLANTED.reduce((sum, [, , capacity]) => sum + capacity, 0);

const scatterSource = [
  `const TREE_CELL = ${GRID.cell};`,
  `const WRAP_CELLS = ${WORLD_WRAP / GRID.cell};`,
  `const RING_CELLS = ${GRID.size};`,
  `const TREE_RINGS = ${GRID.rings}u;`,
  `const SETTLE = ${SETTLE};`,
  `const CLEARINGS = ${CLEARINGS};`,
  `const DETAIL = array(${DETAIL.map((limit) => limit.toFixed(1)).join(', ')});`,
  `const FADE = ${FADE};`,
  `const PALM_DRAWS = 0u;`,
  `const TREE_DRAWS = ${BROADLEAVES}u;`,
  `const SHADOW_DRAWS = ${SHADOWS}u;`,
  `const FIRST_INSTANCE = array(${firstInstance.map((n) => `${n}u`).join(', ')});`,
  `const CAPACITY = array(${PLANTED.map(([, , capacity]) => `${capacity}u`).join(', ')});`,
  scatterShader,
].join('\n');

const glowSource = [
  ...Object.entries(GlowKind).map(([name, id]) => `const ${name.toUpperCase()} = ${id}u;`),
  glowShader,
].join('\n');

/** The tiles of the grid that may have trees in view: [x, z, ring, 0] each. */
function plantedTiles({ position: [x, y, z], forward, corner }: Camera) {
  const tiles: number[] = [];
  const islands = islandsAround(x, z, 1);
  for (let ring = 0; ring < GRID.rings; ring++) {
    const cell = GRID.cell * 2 ** ring;
    const width = cell * GRID.tile;
    const reach = (GRID.size * cell) / 2;
    const near = islands.filter((i) => Math.hypot(i.x - x, i.z - z) < reach * 1.42 + 2 * i.radius);
    if (near.length === 0) continue;
    // Coordinates wrap like `frame.worldCamera`.
    const [cx, cz] = [Math.floor((x % WORLD_WRAP) / cell), Math.floor((z % WORLD_WRAP) / cell)];
    const [ox, oz] = [cx * cell - (x % WORLD_WRAP), cz * cell - (z % WORLD_WRAP)];
    const extent = 0.71 * width + 45;
    for (let a = -GRID.size / 2; a < GRID.size / 2; a += GRID.tile) {
      for (let b = -GRID.size / 2; b < GRID.size / 2; b += GRID.tile) {
        const [px, pz] = [ox + a * cell + width / 2, oz + b * cell + width / 2];
        const far = Math.hypot(px, pz);
        if (far > reach + extent || (ring > 0 && far < reach / 2 - extent)) continue;
        if (near.every((i) => Math.hypot(i.x - x - px, i.z - z - pz) > 2 * i.radius + extent)) {
          continue;
        }
        // The ground may be anywhere between the sea and the highest peak.
        const height = 150 - y;
        const radius = extent + Math.min(0.5 * far, 500);
        const ahead = px * forward[0] + height * forward[1] + pz * forward[2];
        const aside = Math.sqrt(Math.max(px * px + pz * pz + height * height - ahead * ahead, 0));
        if (aside < Math.max(ahead + radius, 0) * corner + radius)
          tiles.push(cx + a, cz + b, ring, 0);
      }
    }
  }
  return tiles;
}

type Batch = { mesh: Mesh; model: Model; first: number; count: number };

/** Everything that stands, floats or flies in the world. */
export class World {
  readonly #device: GPUDevice;
  readonly #vertices: GPUBuffer;
  readonly #indices: GPUBuffer;
  readonly #meshes = new Map<Model, Mesh[]>();
  readonly #trees: GPUBuffer;
  readonly #draws: GPUBuffer;
  readonly #props: GPUBuffer;
  readonly #clearings: GPUBuffer;
  readonly #tiles: GPUBuffer;
  readonly #emptyDraws: Uint32Array<ArrayBuffer>;
  readonly #population = new Population();
  readonly #staging = new DataView(new ArrayBuffer(PROPS * INSTANCE));
  readonly #glows: GPUBuffer;
  readonly #planting: Resources;
  readonly #shining: Resources;
  #glowCount = 0;
  #batches: Batch[] = [];
  #pipelines?: {
    populate: ComputeKernel;
    crowns: RasterPipeline;
    solid: RasterPipeline;
    shadow: RasterPipeline;
    decal: RasterPipeline;
    glow: RasterPipeline;
  };

  constructor(device: GPUDevice) {
    this.#device = device;
    const buffer = (size: number, usage: number) =>
      device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });

    const built = Object.entries(MODELS).flatMap(([model, details]) =>
      details.map((build) => ({ model: model as Model, mesh: build() as WorldMesh })),
    );
    const total = (size: (mesh: WorldMesh) => number) =>
      built.reduce((sum, { mesh }) => sum + size(mesh), 0);
    this.#vertices = buffer(
      total((m) => m.vertices.byteLength),
      GPUBufferUsage.VERTEX,
    );
    this.#indices = buffer(
      total((m) => m.indices.byteLength),
      GPUBufferUsage.INDEX,
    );
    let [base, first] = [0, 0];
    for (const { model, mesh } of built) {
      const { vertices, indices } = mesh;
      device.queue.writeBuffer(this.#vertices, base * WORLD_VERTEX, vertices);
      device.queue.writeBuffer(this.#indices, first * 4, indices);
      const entry = { count: indices.length, first, base };
      this.#meshes.set(model, [...(this.#meshes.get(model) ?? []), entry]);
      base += vertices.byteLength / WORLD_VERTEX;
      first += indices.length;
    }

    this.#trees = buffer(TREES * INSTANCE, GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX);
    this.#props = buffer(PROPS * INSTANCE, GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX);
    this.#draws = buffer(PLANTED.length * DRAW, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);
    this.#glows = buffer(GLOWS * GLOW * 4, GPUBufferUsage.STORAGE);
    const groups = GRID.rings * (GRID.size / GRID.tile) ** 2 + Math.ceil(PROPS / 64);
    this.#tiles = buffer(groups * 16, GPUBufferUsage.STORAGE);
    this.#clearings = buffer(CLEARINGS * 16, GPUBufferUsage.UNIFORM);
    this.#planting = {
      instances: { buffer: this.#trees },
      draws: { buffer: this.#draws },
      clearings: { buffer: this.#clearings },
      tiles: { buffer: this.#tiles },
      props: { buffer: this.#props },
    };
    this.#shining = { glows: { buffer: this.#glows } };
    this.#emptyDraws = new Uint32Array(
      PLANTED.flatMap(([model, detail]) => {
        const mesh = this.#meshes.get(model)?.[detail] as Mesh;
        return [mesh.count, 0, mesh.first, mesh.base, 0];
      }),
    );
  }

  /** Where the nearest gulls and the nearest large ship are, relative to the camera in metres. */
  get heard() {
    return this.#population.heard;
  }

  /** For all but the first image. */
  async compile(heights: Heights) {
    const device = this.#device;
    this.#population.heights = heights;
    const populate = new ComputeKernel(device, scatterSource, 'populate');
    const raster = (
      vertex: string,
      fragment: string,
      depthWriteEnabled: boolean,
      { source = worldShader, ...changes }: Partial<RasterOptions> & { source?: string } = {},
    ) =>
      new RasterPipeline(device, source, {
        vertex,
        fragment,
        buffers: BUFFERS,
        targets: OVERLAY.targets,
        multisample: OVERLAY.multisample,
        depthStencil: { format: OVERLAY.depth, depthWriteEnabled, depthCompare: 'greater' },
        ...changes,
      });
    const opaque = { targets: OVERLAY.targets.map(({ format }) => ({ format })) };
    const solid = raster('worldVertex', 'worldFragment', true, opaque);
    // The far side of a crown is hidden by the near one, while fronds have two sides.
    const crowns = raster('worldVertex', 'worldFragment', true, {
      ...opaque,
      primitive: { cullMode: 'back' },
    });
    const shadow = raster('shadowVertex', 'shadowFragment', true);
    const decal = raster('decalVertex', 'decalFragment', false);
    const glow = raster('glowVertex', 'glowFragment', false, {
      source: glowSource,
      buffers: [],
      primitive: { topology: 'triangle-strip' },
    });
    await pipelinesReady(device);
    this.#pipelines = { populate, crowns, solid, shadow, decal, glow };
  }

  /** Decides what there is to draw. Comes before `draw`, outside of any pass. */
  update(
    encoder: GPUCommandEncoder,
    resources: Resources,
    view: Camera,
    aircraft: { position: Vec3; velocity: Vec3 },
    sun: number,
    gloom: (x: number, z: number) => number,
    wind: [number, number],
    time: number,
    profiler: Profiler,
  ) {
    if (!this.#pipelines) return;
    const population = this.#population;
    population.update(view, aircraft, sun, gloom, Math.atan2(wind[0], -wind[1]), time);
    const count = this.#stage();
    const { queue } = this.#device;
    queue.writeBuffer(this.#props, 0, this.#staging.buffer, 0, count * INSTANCE);
    const glows = population.glows.slice(0, GLOWS);
    this.#glowCount = glows.length;
    const floats = ({ at, radius, color, grounded, axis, kind }: Glow) => [
      ...[...at, radius, ...color, grounded ? 1 : 0, ...axis, kind],
    ];
    queue.writeBuffer(this.#glows, 0, new Float32Array(glows.flatMap(floats)));
    const clearings = new Float32Array(CLEARINGS * 4);
    clearings.set(population.clearings.slice(0, CLEARINGS).flat());
    queue.writeBuffer(this.#clearings, 0, clearings);
    queue.writeBuffer(this.#draws, 0, this.#emptyDraws);

    const tiles = plantedTiles(view);
    for (let group = 0; group * 64 < count; group++) tiles.push(group, 0, SETTLE, 0);
    queue.writeBuffer(this.#tiles, 0, new Int32Array(tiles));
    if (tiles.length === 0) return;
    const pass = encoder.beginComputePass(profiler.mark('world'));
    this.#pipelines.populate.dispatch(pass, { ...resources, ...this.#planting }, tiles.length / 4);
    pass.end();
  }

  /** Writes the instances of the CPU into memory, one batch per mesh, and returns how many. */
  #stage() {
    this.#batches = [];
    let count = 0;
    for (const [model, details] of this.#population.instances) {
      details.forEach((instances, detail) => {
        const mesh = this.#meshes.get(model)?.[detail];
        const fitting = instances.slice(0, PROPS - count);
        if (!mesh || fitting.length === 0) return;
        this.#batches.push({ mesh, model, first: count, count: fitting.length });
        for (const instance of fitting) this.#write(count++, instance);
      });
    }
    // The buffer is processed in groups, whose remainder has to stay inert.
    for (let i = count; i < Math.min(Math.ceil(count / 64) * 64, PROPS); i++) {
      this.#staging.setFloat32(i * INSTANCE + 12, 0, true);
    }
    return Math.min(Math.ceil(count / 64) * 64, PROPS);
  }

  #write(
    index: number,
    { at, scale, turn, tint, accent, random, grounded, samples, phase }: Instance,
  ) {
    const view = this.#staging;
    const start = index * INSTANCE;
    [...at, scale, ...turn].forEach((value, k) => {
      view.setFloat32(start + k * 4, value, true);
    });
    [tint, accent].forEach((color, k) => {
      [...color.map(Math.sqrt), random].forEach((value, c) => {
        view.setUint8(start + 32 + k * 4 + c, Math.min(Math.round(value * 255), 255));
      });
    });
    view.setFloat32(start + 40, (grounded ? 1 : 0) + 2 * samples, true);
    view.setFloat32(start + 44, phase, true);
  }

  /** Comes after the backdrop and before anything translucent. */
  draw(pass: GPURenderPassEncoder, resources: Resources, [width, height]: [number, number]) {
    if (!this.#pipelines) return;
    const { shadow, decal, crowns, solid } = this.#pipelines;
    pass.setVertexBuffer(0, this.#vertices);
    pass.setIndexBuffer(this.#indices, 'uint32');
    const drawProps = (wanted: (model: Model) => boolean) => {
      for (const { mesh, model, first, count } of this.#batches) {
        if (!wanted(model)) continue;
        pass.setVertexBuffer(1, this.#props, first * INSTANCE);
        pass.drawIndexed(mesh.count, count, mesh.first, mesh.base);
      }
    };
    const drawTrees = (from: number, to: number) => {
      for (let i = from; i < to; i++) {
        pass.setVertexBuffer(1, this.#trees, (firstInstance[i] ?? 0) * INSTANCE);
        pass.drawIndexedIndirect(this.#draws, i * DRAW);
      }
    };
    decal.bind(pass, resources);
    drawProps((model) => DECALS.has(model));
    // All shadows share one depth, so that they never add up where they overlap.
    pass.setViewport(0, 0, width, height, 1e-6, 1e-6);
    shadow.bind(pass, resources);
    drawTrees(SHADOWS, PLANTED.length);
    drawProps((model) => !DECALS.has(model) && !SWIMMERS.has(model));
    pass.setViewport(0, 0, width, height, 0, 1);
    crowns.bind(pass, resources);
    drawTrees(BROADLEAVES, SHADOWS);
    solid.bind(pass, resources);
    drawTrees(0, BROADLEAVES);
    drawProps((model) => !DECALS.has(model));
  }

  /** Comes last, after whatever hides it. */
  drawGlows(pass: GPURenderPassEncoder, resources: Resources) {
    if (!this.#pipelines || this.#glowCount === 0) return;
    this.#pipelines.glow.bind(pass, { ...resources, ...this.#shining });
    pass.draw(4, this.#glowCount);
  }
}
