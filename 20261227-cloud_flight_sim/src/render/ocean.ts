import { createMemory, createStorageTexture, mipsOf } from '../gpu/memory.ts';
import type { Resources } from '../gpu/pass.ts';
import type { Recorder } from '../gpu/recorder.ts';
import type { Vec3 } from '../linear/vec3.ts';
import type { LayerKernels } from './resources.ts';

/** Tile sizes of the cascades in metres; mutually irregular so repeats never line up. */
export const WAVE_LENGTHS = [1270, 211, 37] as const;
const N = 256;
const CASCADES = WAVE_LENGTHS.length;
const MIPS = 8;

/** Simulates the ocean surface as cascaded FFTs and exposes its slope and height maps. */
export class Ocean {
  readonly views: Resources;
  readonly #device: GPUDevice;
  readonly #kernels: LayerKernels;
  readonly #mips: GPUTextureView[];
  readonly #internal: Resources;
  readonly #rows: GPUBufferBinding;
  readonly #columns: GPUBufferBinding;
  readonly #origin: GPUBufferBinding;
  #windSpeed = -1;

  constructor(device: GPUDevice, kernels: LayerKernels) {
    this.#device = device;
    this.#kernels = kernels;
    const texture = createStorageTexture(device, [N, N, CASCADES], { mipLevelCount: MIPS });
    this.#mips = mipsOf(texture);
    const storage = (size: number) => createMemory(device, size, GPUBufferUsage.STORAGE);
    const bytes = N * N * CASCADES * 16;
    const tail = storage(32 * 4);
    this.#internal = { spectrum: storage(bytes), field: storage(bytes), waveInfoOut: tail };
    this.#origin = createMemory(device, 48, GPUBufferUsage.UNIFORM);
    const strides = (along: number, apart: number) => {
      const strides = createMemory(device, 8, GPUBufferUsage.UNIFORM);
      device.queue.writeBuffer(strides.buffer, 0, new Uint32Array([along, apart]));
      return strides;
    };
    this.#rows = strides(1, N);
    this.#columns = strides(N, 1);
    this.views = {
      waves: texture.createView({ dimension: '2d-array' }),
      waveTail: tail,
      waveOrigin: this.#origin,
    };
  }

  /** With `moving`, waves go on to the time of the frame. */
  update(recorder: Recorder, globals: Resources, camera: Vec3, windSpeed: number, moving: boolean) {
    // Tile offsets are reduced in double precision so waves stay put far from the origin.
    const origin = WAVE_LENGTHS.flatMap((length) => [
      (camera[0] / length) % 1,
      (camera[2] / length) % 1,
      0,
      0,
    ]);
    this.#device.queue.writeBuffer(this.#origin.buffer, 0, new Float32Array(origin));
    if (!moving) return;

    const resources = { ...globals, ...this.#internal };
    const pass = recorder.compute('sea waves');
    if (windSpeed !== this.#windSpeed) {
      this.#windSpeed = windSpeed;
      this.#kernels.initSpectrum.dispatch(pass, resources, N / 8, N / 8, CASCADES);
      this.#kernels.initTail.dispatch(pass, resources, 1);
    }
    this.#kernels.evolve.dispatch(pass, resources, N / 8, N / 8, CASCADES);
    const [wavesOut] = this.#mips as [GPUTextureView];
    for (const strides of [this.#rows, this.#columns]) {
      this.#kernels.transformLines.dispatch(pass, { ...resources, strides, wavesOut }, N, CASCADES);
    }
    for (let i = 1; i < MIPS; i++) {
      const groups = Math.ceil((N >> i) / 8);
      const io = {
        wavesMip: this.#mips[i - 1] as GPUTextureView,
        wavesOut: this.#mips[i] as GPUTextureView,
      };
      this.#kernels.waveMip.dispatch(pass, { ...resources, ...io }, groups, groups, CASCADES);
    }
    pass.end();
  }
}
