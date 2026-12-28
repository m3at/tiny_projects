import { ComputeKernel, pipelinesReady, type Resources } from '../gpu/pass.ts';
import type { Profiler } from '../gpu/profiler.ts';
import { landTilesShader, terrainGenerateShader } from '../shaders/index.ts';
import { BRICKS_PER_LEVEL, BrickBuffer, brickSlot, Clipmap, SIDE } from './clipmap.ts';
import type { LayerKernels, VolumeKernels } from './resources.ts';
import { Survey } from './survey.ts';

// Mirrors the constants in terrain.wgsl and terrain_generate.wgsl.
const LEVELS = 7;
/** Blocks along each side of a level whose highest point is known, and along each side of a brick. */
const SUMMITS = 32;
const SUMMITS_PER_BRICK = 2;
const SIZE = 1024;
const TEXEL = 2;
const BRICK = 64;
/** A brick with the margin that smoothing needs. */
const RAW = 72;
/** Texels of the close-up detail and its layers, as in land_tiles.wgsl. */
const TILE = 1024;
const TILE_LAYERS = 3;
const TILE_MIPS = 9;
/** Texels across, up and along both arches (arches.wgsl). */
const ARCH_FIELD = [96, 64, 192] as const;
/** Enough for a whole row and column per level, so that fast flight never outruns the clipmap. */
const BRICKS_PER_FRAME = 32;

/** Streams the island heightfield around the camera. */
export class Terrain {
  readonly views: Resources;
  readonly survey: Survey;
  readonly #generate: ComputeKernel;
  readonly #kernels: LayerKernels & Pick<VolumeKernels, 'bakeArches'>;
  readonly #outputs: Resources;
  readonly #levels: GPUTextureView[];
  readonly #clipmap = new Clipmap(LEVELS, BRICK * TEXEL);
  readonly #bricks: BrickBuffer;
  readonly #summits: GPUBuffer;

  readonly #device: GPUDevice;
  readonly #tiles: GPUTexture;
  readonly #arches: GPUTextureView;

  constructor(device: GPUDevice, kernels: LayerKernels, volumes: VolumeKernels) {
    this.#device = device;
    this.#kernels = { ...kernels, bakeArches: volumes.bakeArches };
    this.#generate = new ComputeKernel(device, terrainGenerateShader, 'generateTerrain');
    this.#bricks = new BrickBuffer(device, LEVELS);
    const layers = (label: string, format: GPUTextureFormat) =>
      device.createTexture({
        label,
        size: [SIZE, SIZE, LEVELS],
        format,
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      });
    const field = layers('terrain', 'rgba16float');
    const cover = layers('terrain cover', 'rgba8unorm').createView({ dimension: '2d-array' });
    this.#levels = Array.from({ length: LEVELS }, (_, baseArrayLayer) =>
      field.createView({ dimension: '2d-array', baseArrayLayer, arrayLayerCount: 1 }),
    );
    const raw = device.createBuffer({
      label: 'terrain raw',
      size: BRICKS_PER_LEVEL * RAW ** 2 * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    this.#summits = device.createBuffer({
      label: 'summits',
      size: LEVELS * SUMMITS ** 2 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const summits = { buffer: this.#summits };
    this.#outputs = { raw: { buffer: raw }, coverOut: cover, summits };
    this.survey = new Survey(device, this.#generate, { coverOut: cover });
    this.#tiles = device.createTexture({
      label: 'land tiles',
      size: [TILE, TILE, TILE_LAYERS],
      format: 'rgba8unorm',
      mipLevelCount: TILE_MIPS,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.#arches = device
      .createTexture({
        label: 'arches',
        size: [...ARCH_FIELD],
        dimension: '3d',
        format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      })
      .createView();
    this.views = {
      summits,
      archField: this.#arches,
      terrainField: field.createView({ dimension: '2d-array' }),
      terrainCover: cover,
      groundTile: this.#tiles.createView({ dimension: '2d-array' }),
    };
  }

  /**
   * Bakes the close-up detail, and the arches, which are solid until then. Separate from the constructor
   * because the first image can do without.
   */
  async compile(globals: Resources) {
    const bake = new ComputeKernel(this.#device, landTilesShader, 'bakeGround');
    await pipelinesReady(this.#device);
    const mips = Array.from({ length: TILE_MIPS }, (_, baseMipLevel) =>
      this.#tiles.createView({ dimension: '2d-array', baseMipLevel, mipLevelCount: 1 }),
    );
    const encoder = this.#device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    mips.forEach((groundOut, level) => {
      const n = Math.ceil(TILE / 8 / 2 ** level);
      const groundMip = mips[level - 1];
      if (groundMip) {
        this.#kernels.downsampleGround.dispatch(
          pass,
          { ...globals, groundOut, groundMip },
          n,
          n,
          TILE_LAYERS,
        );
      } else {
        bake.dispatch(pass, { groundOut }, n, n, TILE_LAYERS);
      }
    });
    const [across, up, along] = ARCH_FIELD;
    const volumeOut = this.#arches;
    this.#kernels.bakeArches.dispatch(pass, { volumeOut }, across / 8, up / 8, along);
    pass.end();
    this.#device.queue.submit([encoder.finish()]);
  }

  update(
    encoder: GPUCommandEncoder,
    globals: Resources,
    x: number,
    z: number,
    profiler: Profiler,
    flush: boolean,
  ) {
    const batches = this.#clipmap.advance(x, z, flush ? BRICKS_PER_LEVEL : BRICKS_PER_FRAME);
    if (batches.every((batch) => batch.length === 0)) return;
    const pass = encoder.beginComputePass(profiler.mark('terrain bricks'));
    const visits: (() => void)[] = [];
    batches.forEach((batch, level) => {
      for (const brick of batch) {
        const slot = brickSlot(brick);
        const [column, row] = [slot % SIDE, Math.floor(slot / SIDE)];
        for (let i = 0; i < SUMMITS_PER_BRICK; i++) {
          const line = (level * SIDE + row) * SUMMITS_PER_BRICK + i;
          const at = line * SUMMITS + column * SUMMITS_PER_BRICK;
          this.#device.queue.writeBuffer(this.#summits, at * 4, new Uint32Array(SUMMITS_PER_BRICK));
        }
      }
    });
    this.#bricks.upload(batches, (count, level, bricks) =>
      visits.push(() => {
        const resources = { ...globals, ...this.#outputs, bricks };
        this.#generate.dispatch(pass, resources, (count * RAW) / 8, RAW / 8);
        const views = {
          fieldOut: this.#levels[level] as GPUTextureView,
          // The outermost levels do without.
          wider: (this.#levels[level + 2] ?? this.#levels[0]) as GPUTextureView,
        };
        this.#kernels.measureTerrain.dispatch(
          pass,
          { ...resources, ...views },
          (count * BRICK) / 8,
          BRICK / 8,
        );
      }),
    );
    // Coarse levels first, which finer ones look at.
    for (const visit of visits.reverse()) visit();
    pass.end();
  }
}
