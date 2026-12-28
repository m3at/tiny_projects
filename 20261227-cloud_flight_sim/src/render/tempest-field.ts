import { createMemory, createVolume } from '../gpu/memory.ts';
import {
  type ComputeKernel,
  compiled,
  computeKernels,
  RasterPipeline,
  type Resources,
} from '../gpu/pass.ts';
import type { Recorder } from '../gpu/recorder.ts';
import { tempestMarchShader, tempestVolumesShader } from '../shaders/index.ts';

// Mirrors the constants in tempest.wgsl.
const FIELD_SIZE = [384, 128, 64] as const;
const LIGHT_SIZE = [96, 64, 32] as const;
const WORKGROUP = 8;

/** Per frame: the shape is baked once. */
const FIELD_SLICES = 4;
/** The light follows the sun and the turning storm by this part of a slice per frame. */
const LIGHT_SHARE = 2;

const KERNELS = ['bakeTempest', 'lightTempest', 'lightMain'] as const;

type Size = readonly [number, number, number];

/** The volumes of the great storm, made when the first one is near, and the pass that draws it. */
export class TempestField {
  readonly #device: GPUDevice;
  #kernels?: Record<(typeof KERNELS)[number], ComputeKernel>;
  /** Lays it over the clouds, given its `views`. */
  march?: RasterPipeline;
  #volumes?: ReturnType<TempestField['allocate']>;
  #baked = 0;
  /** Such parts of slices so far. */
  #lit = 0;

  constructor(device: GPUDevice) {
    this.#device = device;
  }

  /** What other passes need to sample it, and lights the clouds below it, once it can be seen. */
  get shading() {
    if (!this.ready || !this.#volumes || !this.#kernels) return undefined;
    return { views: this.#volumes.views, light: this.#kernels.lightMain };
  }

  get ready() {
    return this.#lit >= LIGHT_SIZE[2] * LIGHT_SHARE;
  }

  /** For all but the first image. */
  async compile() {
    const kernels = computeKernels(this.#device, tempestVolumesShader, KERNELS);
    const march = new RasterPipeline(this.#device, tempestMarchShader, {
      fragment: 'marchTempest',
      targets: ['rgba16float', 'r32float'],
    });
    [this.#kernels, this.march] = await compiled(this.#device, [kernels, march] as const);
  }

  private allocate() {
    const slice = () => createMemory(this.#device, 16, GPUBufferUsage.UNIFORM);
    return {
      bakeSlice: slice(),
      lightSlice: slice(),
      views: {
        tempestField: createVolume(this.#device, FIELD_SIZE),
        tempestLight: createVolume(this.#device, LIGHT_SIZE),
      },
    };
  }

  /** Bakes and lights the volumes over time. */
  update(recorder: Recorder, resources: Resources, flush: boolean) {
    if (!this.#kernels) return;
    const { bakeTempest, lightTempest } = this.#kernels;
    this.#volumes ??= this.allocate();
    const { bakeSlice, lightSlice, views } = this.#volumes;
    const all = { ...resources, ...views };
    const pass = recorder.compute('storm shape');
    const fill = (
      kernel: ComputeKernel,
      tempestSlice: GPUBufferBinding,
      volumeOut: GPUBindingResource,
      [x, y, z]: Size,
      [width, height, depth]: Size,
    ) => {
      const { buffer } = tempestSlice;
      this.#device.queue.writeBuffer(buffer, 0, new Uint32Array([x, y, z, 0]));
      const bound = { ...all, tempestSlice, volumeOut };
      kernel.dispatch(pass, bound, width / WORKGROUP, height / WORKGROUP, depth);
    };
    if (this.#baked < FIELD_SIZE[2]) {
      const [width, height, depth] = FIELD_SIZE;
      const from = [0, 0, this.#baked] as const;
      const size = [width, height, flush ? depth - this.#baked : FIELD_SLICES] as const;
      fill(bakeTempest, bakeSlice, views.tempestField, from, size);
      this.#baked += size[2];
    }
    if (this.#baked >= FIELD_SIZE[2]) {
      const [width, height, depth] = LIGHT_SIZE;
      const parts = depth * LIGHT_SHARE;
      const part = this.#lit % parts;
      const share = width / LIGHT_SHARE;
      const from = [(part % LIGHT_SHARE) * share, 0, Math.floor(part / LIGHT_SHARE)] as const;
      if (flush) fill(lightTempest, lightSlice, views.tempestLight, [0, 0, 0], LIGHT_SIZE);
      else fill(lightTempest, lightSlice, views.tempestLight, from, [share, height, 1]);
      this.#lit += flush ? parts : 1;
    }
    pass.end();
  }
}
