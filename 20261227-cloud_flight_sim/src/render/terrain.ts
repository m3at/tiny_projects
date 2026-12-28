import { createMemory, createStorageTexture, createVolume, mipsOf } from '../gpu/memory.ts';
import { ComputeKernel, compiled, type Resources } from '../gpu/pass.ts';
import type { Recorder } from '../gpu/recorder.ts';
import { bake, type Part, startingAt } from '../gpu/work.ts';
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
/** Rows of the one and slices of the other that are baked at once. */
const TILE_ROWS = 128;
const ARCH_SLICES = 48;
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
    const size = [SIZE, SIZE, LEVELS];
    const field = createStorageTexture(device, size);
    const all = { dimension: '2d-array' } as const;
    const cover = createStorageTexture(device, size, { format: 'rgba8unorm' }).createView(all);
    this.#levels = Array.from({ length: LEVELS }, (_, baseArrayLayer) =>
      field.createView({ ...all, baseArrayLayer, arrayLayerCount: 1 }),
    );
    const { STORAGE } = GPUBufferUsage;
    const raw = createMemory(device, BRICKS_PER_LEVEL * RAW ** 2 * 4, STORAGE);
    const summits = createMemory(device, LEVELS * SUMMITS ** 2 * 4, STORAGE);
    this.#summits = summits.buffer;
    this.#outputs = { raw, coverOut: cover, summits };
    this.survey = new Survey(device, this.#generate, { coverOut: cover });
    this.#tiles = createStorageTexture(device, [TILE, TILE, TILE_LAYERS], {
      format: 'rgba8unorm',
      mipLevelCount: TILE_MIPS,
    });
    this.#arches = createVolume(device, ARCH_FIELD);
    this.views = {
      summits,
      archField: this.#arches,
      terrainField: field.createView(all),
      terrainCover: cover,
      groundTile: this.#tiles.createView(all),
    };
  }

  /**
   * Bakes the close-up detail, and the arches, which are solid until then. Separate from the constructor
   * because the first image can do without.
   */
  async compile(globals: Resources) {
    const device = this.#device;
    const ground = await compiled(device, new ComputeKernel(device, landTilesShader, 'bakeGround'));
    const mips = mipsOf(this.#tiles);
    const parts: Part[] = [];
    for (let layer = 0; layer < TILE_LAYERS; layer++) {
      for (let row = 0; row < TILE; row += TILE_ROWS) {
        const resources = { groundOut: mips[0], ...startingAt(device, 0, row, layer) } as Resources;
        parts.push((pass) => ground.dispatch(pass, resources, TILE / 8, TILE_ROWS / 8));
      }
    }
    mips.slice(1).forEach((groundOut, level) => {
      const n = Math.ceil(TILE / 16 / 2 ** level);
      const resources = { ...globals, groundOut, groundMip: mips[level] } as Resources;
      parts.push((pass) =>
        this.#kernels.downsampleGround.dispatch(pass, resources, n, n, TILE_LAYERS),
      );
    });
    const [across, up, along] = ARCH_FIELD;
    for (let slice = 0; slice < along; slice += ARCH_SLICES) {
      const resources = { volumeOut: this.#arches, ...startingAt(device, 0, 0, slice) };
      parts.push((pass) =>
        this.#kernels.bakeArches.dispatch(pass, resources, across / 8, up / 8, ARCH_SLICES),
      );
    }
    bake(device, 'ground', parts);
  }

  update(recorder: Recorder, globals: Resources, x: number, z: number, flush: boolean) {
    const batches = this.#clipmap.advance(x, z, flush ? BRICKS_PER_LEVEL : BRICKS_PER_FRAME);
    if (batches.every((batch) => batch.length === 0)) return;
    const visits: Part[] = [];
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
    this.#bricks.upload(batches, (count, bricks, level) =>
      visits.push((pass) => {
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
    recorder.computeAll('terrain bricks', visits.reverse(), flush);
  }
}
