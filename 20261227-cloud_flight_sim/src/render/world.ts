import { createMemory } from '../gpu/memory.ts';
import {
  ComputeKernel,
  compiled,
  type RasterOptions,
  RasterPipeline,
  type Resources,
} from '../gpu/pass.ts';
import type { Recorder } from '../gpu/recorder.ts';
import type { Vec3 } from '../linear/vec3.ts';
import { glowShader, scatterShader, worldShader } from '../shaders/index.ts';
import { OVERLAY } from './aircraft.ts';
import { WORLD_WRAP } from './clipmap.ts';
import { islandsAround } from './islands.ts';

import {
  BROADLEAVES,
  CLEARINGS,
  firstInstance,
  GRID,
  PLANTED,
  SETTLE,
  SHADOWS,
  TREES,
} from './planting.ts';
import { type Camera, type Glow, type Instance, Population } from './population.ts';
import type { Heights } from './survey.ts';
import { MODELS, type Model, WORLD_VERTEX, type WorldMesh } from './world-mesh.ts';

/** Bytes per instance; see instance.wgsl. */
const INSTANCE = 48;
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
  /** How many trees of each kind the GPU has planted, and that on its way to the CPU. */
  readonly #planted: GPUBuffer;
  readonly #counts: GPUBuffer;
  /**
   * Trees to draw of each kind: as many as a few images ago, and some more. Draws whose size the GPU itself has
   * written make some Adreno GPUs hang: https://github.com/bevyengine/bevy/issues/26691
   */
  readonly #drawn = PLANTED.map(() => 0);
  #counting = false;
  readonly #props: GPUBuffer;
  readonly #clearings: GPUBuffer;
  readonly #tiles: GPUBuffer;
  readonly #population = new Population();
  readonly #staging = new Float32Array((PROPS * INSTANCE) / 4);
  /** The same memory. */
  readonly #bytes = new Uint8ClampedArray(this.#staging.buffer);
  readonly #lights = new Float32Array(GLOWS * GLOW);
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
    const buffer = (size: number, usage: number) => createMemory(device, size, usage).buffer;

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
    const size = PLANTED.length * 4;
    this.#planted = buffer(size, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    this.#counts = device.createBuffer({
      size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    this.#glows = buffer(GLOWS * GLOW * 4, GPUBufferUsage.STORAGE);
    const groups = GRID.rings * (GRID.size / GRID.tile) ** 2 + Math.ceil(PROPS / 64);
    this.#tiles = buffer(groups * 16, GPUBufferUsage.STORAGE);
    this.#clearings = buffer(CLEARINGS * 16, GPUBufferUsage.UNIFORM);
    this.#planting = {
      instances: { buffer: this.#trees },
      planted: { buffer: this.#planted },
      clearings: { buffer: this.#clearings },
      tiles: { buffer: this.#tiles },
      props: { buffer: this.#props },
    };
    this.#shining = { glows: { buffer: this.#glows } };
  }

  /** Where the nearest gulls and the nearest large ship are, relative to the camera in metres. */
  get heard() {
    return this.#population.heard;
  }

  /** For all but the first image. */
  async compile(heights: Heights) {
    const device = this.#device;
    this.#population.heights = heights;
    const populate = new ComputeKernel(device, scatterShader, 'populate');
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
      source: glowShader,
      buffers: [],
      primitive: { topology: 'triangle-strip' },
    });
    this.#pipelines = await compiled(device, { populate, crowns, solid, shadow, decal, glow });
  }

  /** Decides what there is to draw. Comes before `draw`, outside of any pass. Call what it returns after submitting. */
  update(
    recorder: Recorder,
    resources: Resources,
    view: Camera,
    aircraft: { position: Vec3; velocity: Vec3 },
    sun: number,
    gloom: (x: number, z: number) => number,
    wind: [number, number],
    time: number,
  ): () => void {
    if (!this.#pipelines) return () => {};
    const population = this.#population;
    population.update(view, aircraft, sun, gloom, Math.atan2(wind[0], -wind[1]), time);
    const count = this.#stage();
    const { queue } = this.#device;
    queue.writeBuffer(this.#props, 0, this.#staging, 0, (count * INSTANCE) / 4);
    this.#glowCount = Math.min(population.glows.length, GLOWS);
    for (let i = 0; i < this.#glowCount; i++) this.#light(i * GLOW, population.glows[i] as Glow);
    queue.writeBuffer(this.#glows, 0, this.#lights, 0, this.#glowCount * GLOW);
    const clearings = new Float32Array(CLEARINGS * 4);
    clearings.set(population.clearings.slice(0, CLEARINGS).flat());
    queue.writeBuffer(this.#clearings, 0, clearings);

    const tiles = plantedTiles(view);
    for (let group = 0; group * 64 < count; group++) tiles.push(group, 0, SETTLE, 0);
    queue.writeBuffer(this.#tiles, 0, new Int32Array(tiles));
    const drawn = this.#drawn;
    if (tiles.length === 0) {
      drawn.fill(0);
      return () => {};
    }
    const { encoder } = recorder;
    encoder.clearBuffer(this.#planted);
    // Whatever is left of the last image's trees must not be seen among those of this one.
    drawn.forEach((count, i) => {
      const first = (firstInstance[i] ?? 0) * INSTANCE;
      if (count > 0) encoder.clearBuffer(this.#trees, first, count * INSTANCE);
    });
    const pass = recorder.compute('trees planted');
    this.#pipelines.populate.dispatch(pass, { ...resources, ...this.#planting }, tiles.length / 4);
    pass.end();
    if (this.#counting) return () => {};
    this.#counting = true;
    const counts = this.#counts;
    encoder.copyBufferToBuffer(this.#planted, 0, counts, 0, counts.size);
    return () => {
      void counts.mapAsync(GPUMapMode.READ).then(() => {
        new Uint32Array(counts.getMappedRange()).forEach((count, i) => {
          drawn[i] = count && Math.min(Math.ceil(count * 1.25) + 8, PLANTED[i]?.[2] ?? 0);
        });
        counts.unmap();
        this.#counting = false;
      });
    };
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
      this.#staging[(i * INSTANCE) / 4 + 3] = 0;
    }
    return Math.min(Math.ceil(count / 64) * 64, PROPS);
  }

  #write(
    index: number,
    { at, scale, turn, tint, accent, random, grounded, samples, phase }: Instance,
  ) {
    // Called hundreds of times per image, so it makes no arrays.
    const [floats, bytes] = [this.#staging, this.#bytes];
    const start = (index * INSTANCE) / 4;
    let i = start;
    for (const value of at) floats[i++] = value;
    floats[i++] = scale;
    for (const value of turn) floats[i++] = value;
    i *= 4;
    for (const value of tint) bytes[i++] = Math.sqrt(value) * 255;
    bytes[i++] = random * 255;
    for (const value of accent) bytes[i++] = Math.sqrt(value) * 255;
    bytes[i++] = random * 255;
    floats[start + 10] = (grounded ? 1 : 0) + 2 * samples;
    floats[start + 11] = phase;
  }

  /** Writes a glow into memory, as in glow.wgsl. */
  #light(start: number, { at, radius, color, grounded, axis, kind }: Glow) {
    const floats = this.#lights;
    let i = start;
    for (const value of at) floats[i++] = value;
    floats[i++] = radius;
    for (const value of color) floats[i++] = value;
    floats[i++] = grounded ? 1 : 0;
    for (const value of axis) floats[i++] = value;
    floats[i] = kind;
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
        const [model, detail] = PLANTED[i] as (typeof PLANTED)[number];
        const mesh = this.#meshes.get(model)?.[detail] as Mesh;
        const count = this.#drawn[i] ?? 0;
        if (count > 0) pass.drawIndexed(mesh.count, count, mesh.first, mesh.base);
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
