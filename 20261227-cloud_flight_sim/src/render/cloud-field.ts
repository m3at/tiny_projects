import type { ComputeKernel, Resources } from '../gpu/pass.ts';
import type { Profiler } from '../gpu/profiler.ts';
import { BRICKS_PER_LEVEL, BrickBuffer, Clipmap } from './clipmap.ts';
import { bakeNoise, type Samplers, type VolumeKernels } from './resources.ts';

// Mirrors the constants in clouds.wgsl and brick.wgsl.
const LEVELS = 5;
const VOXEL = 32;
const BRICK = 16;
const CLIP_SIZE = 256;
const LIGHT_SIZE = 128;

/** Frames over which the whole light volume is refreshed. */
const LIGHT_CYCLE = 64;
/** Enough for a whole row and column per level, so that fast flight never outruns the clipmap. */
const BRICKS_PER_FRAME = 32;

/** Owns the cloud clipmap and its light volume, and keeps both centred on the camera. */
export class CloudField {
  readonly views: Resources;
  /** Resolves when the volumes that never change are on their way. */
  readonly baked: Promise<void>;
  readonly #generate: ComputeKernel;
  readonly #light: ComputeKernel;
  readonly #clipOut: GPUTextureView;
  readonly #lightOut: GPUTextureView;
  readonly #clipmap = new Clipmap(LEVELS, BRICK * VOXEL);
  readonly #generateBricks: BrickBuffer;
  readonly #lightBricks: BrickBuffer;
  #lightPhase = 0;

  constructor(device: GPUDevice, samplers: Samplers, kernels: VolumeKernels) {
    const noise = bakeNoise(device, samplers, kernels);
    this.baked = noise.baked;
    this.#generate = kernels.generate;
    this.#light = kernels.lightMain;
    this.#generateBricks = new BrickBuffer(device, LEVELS);
    this.#lightBricks = new BrickBuffer(device, LEVELS);

    const volume = (label: string, size: number) =>
      device
        .createTexture({
          label,
          dimension: '3d',
          size: [size, size, size],
          format: 'rgba16float',
          usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
        })
        .createView();
    this.#clipOut = volume('clip field', CLIP_SIZE);
    this.#lightOut = volume('light field', LIGHT_SIZE);
    this.views = {
      clipField: this.#clipOut,
      lightField: this.#lightOut,
      ...noise.views,
    };
  }

  /** Regenerates everything, e.g. after the weather changed. */
  invalidate() {
    this.#clipmap.invalidate();
  }

  /**
   * Generates bricks that entered the clipmap and refreshes part of the light volume.
   * `x` and `z` are in cloud space. With `flush`, everything is brought up to date at once. `storm`
   * is what it takes to light them below the great storm, if there is one, and with `forming` the light keeps up
   * with it.
   */
  update(
    encoder: GPUCommandEncoder,
    globals: Resources,
    x: number,
    z: number,
    profiler: Profiler,
    flush: boolean,
    storm?: { views: Resources; light: ComputeKernel },
    forming = false,
  ) {
    const resources = { ...globals, ...this.views, ...storm?.views };
    const generated = this.#clipmap.advance(x, z, flush ? BRICKS_PER_LEVEL : BRICKS_PER_FRAME);
    if (generated.some((batch) => batch.length > 0)) {
      const pass = encoder.beginComputePass(profiler.mark('cloud bricks'));
      this.#generateBricks.upload(generated, (count, _level, bricks) => {
        this.#generate.dispatch(
          pass,
          { ...resources, volumeOut: this.#clipOut, bricks },
          (count * BRICK) / 8,
          BRICK / 8,
        );
      });
      pass.end();
    }

    const cycle = flush ? 1 : forming ? LIGHT_CYCLE / 8 : LIGHT_CYCLE;
    // Fresh bricks are lit right away; the rest take turns.
    const turns = this.#clipmap.every(cycle, x, z, this.#lightPhase % cycle);
    const lit = turns.map((turn, level) => [...turn, ...(flush ? [] : (generated[level] ?? []))]);
    this.#lightPhase = (this.#lightPhase + 1) % LIGHT_CYCLE;
    const { light } = storm ?? { light: this.#light };
    const pass = encoder.beginComputePass(profiler.mark('cloud light'));
    this.#lightBricks.upload(lit, (count, level, bricks) => {
      light.dispatch(
        pass,
        { ...resources, volumeOut: this.#lightOut, bricks },
        (count * BRICK) / 2 / 8,
        BRICK / 2 / 8,
        LIGHT_SIZE / 2 / 2 ** level,
      );
    });
    pass.end();
  }
}
