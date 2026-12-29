import { createVolume } from '../gpu/memory.ts';
import type { ComputeKernel, Resources } from '../gpu/pass.ts';
import type { Recorder } from '../gpu/recorder.ts';
import type { Part } from '../gpu/work.ts';
import { BRICKS_PER_LEVEL, BrickBuffer, Clipmap } from './clipmap.ts';
import { bakeNoise, type Samplers, type VolumeKernels } from './resources.ts';

// Mirrors the constants in clouds.wgsl and brick.wgsl.
const LEVELS = 5;
const VOXEL = 32;
const BRICK = 16;
const CLIP_SIZE = 256;
const LIGHT_SIZE = 128;

/** Frames over which the whole light volume is refreshed, and those for it while a storm forms. */
const LIGHT_CYCLE = 128;
const HURRIED_CYCLE = 8;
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

    this.#clipOut = createVolume(device, Array(3).fill(CLIP_SIZE), 'rgba8unorm');
    this.#lightOut = createVolume(device, Array(3).fill(LIGHT_SIZE));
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
    recorder: Recorder,
    globals: Resources,
    x: number,
    z: number,
    flush: boolean,
    storm?: { views: Resources; light: ComputeKernel },
    forming = false,
  ) {
    const resources = { ...globals, ...this.views, ...storm?.views };
    const generated = this.#clipmap.advance(x, z, flush ? BRICKS_PER_LEVEL : BRICKS_PER_FRAME);
    if (generated.some((batch) => batch.length > 0)) {
      const parts: Part[] = [];
      this.#generateBricks.upload(generated, (count, bricks) => {
        const bound = { ...resources, clipOut: this.#clipOut, bricks };
        parts.push((pass) => {
          this.#generate.dispatch(pass, bound, (count * BRICK) / 8, BRICK / 8);
        });
      });
      recorder.computeAll('cloud shapes', parts, flush);
    }

    const cycle = flush ? 1 : forming ? HURRIED_CYCLE : LIGHT_CYCLE;
    // Fresh bricks are lit right away; the rest take turns.
    const turns = this.#clipmap.every(cycle, x, z, this.#lightPhase % cycle);
    const lit = turns.map((turn, level) => [...turn, ...(flush ? [] : (generated[level] ?? []))]);
    this.#lightPhase = (this.#lightPhase + 1) % LIGHT_CYCLE;
    const { light } = storm ?? { light: this.#light };
    const parts: Part[] = [];
    // Every dispatch waits for the last, so where there are few bricks, all levels share one.
    const together = lit.flat();
    const batches = together.length > BRICKS_PER_LEVEL ? lit : [together];
    this.#lightBricks.upload(batches, (count, bricks) => {
      const bound = { ...resources, volumeOut: this.#lightOut, bricks };
      const [across, along] = [(count * BRICK) / 2 / 8, BRICK / 2 / 8];
      parts.push((pass) => light.dispatch(pass, bound, across, along, LIGHT_SIZE / 2));
    });
    recorder.computeAll('cloud light', parts, flush);
  }
}
