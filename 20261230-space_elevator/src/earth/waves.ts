import { createMemory, createStorageTexture, mipsOf } from '../gpu/memory.ts';
import { ComputeKernel, type Resources } from '../gpu/pass.ts';
import type { Recorder } from '../gpu/recorder.ts';
import type { Vec3 } from '../linear/vec3.ts';
import { WAVE_LENGTHS } from './layers.ts';

const N = 256;
const CASCADES = WAVE_LENGTHS.length;
const MIPS = 8;
/** Metres. From higher up, single waves do not show. */
const HIGHEST = 40e3;

/** The sea as a sum of three moving tiles, which are Fourier transforms of a spectrum of waves. */
export class Waves {
  readonly resources: Resources;
  readonly #device: GPUDevice;
  readonly #kernels;
  readonly #mips: GPUTextureView[];
  readonly #internal: Resources;
  readonly #lines: Resources[];
  readonly #origin: GPUBufferBinding;
  #begun = false;

  constructor(device: GPUDevice, source: string) {
    this.#device = device;
    const kernel = (name: string) => new ComputeKernel(device, source, name);
    this.#kernels = {
      spectrum: kernel('initSpectrum'),
      tail: kernel('initTail'),
      evolve: kernel('evolve'),
      transform: kernel('transformLines'),
      halve: kernel('waveMip'),
    };
    const texture = createStorageTexture(device, [N, N, CASCADES], { mipLevelCount: MIPS });
    this.#mips = mipsOf(texture);
    const storage = (size: number) => createMemory(device, size, GPUBufferUsage.STORAGE);
    const bytes = N * N * CASCADES * 16;
    const waveTail = storage(32 * 4);
    this.#internal = { spectrum: storage(bytes), field: storage(bytes), waveInfoOut: waveTail };
    this.#origin = createMemory(device, 48, GPUBufferUsage.UNIFORM);
    // How far apart values along a line are, and how far lines are: rows, then columns.
    this.#lines = [
      [1, N],
      [N, 1],
    ].map((steps) => {
      const strides = createMemory(device, 8, GPUBufferUsage.UNIFORM);
      device.queue.writeBuffer(strides.buffer, 0, new Uint32Array(steps));
      return { strides };
    });
    this.resources = {
      waves: texture.createView({ dimension: '2d-array' }),
      wavesSampler: device.createSampler({
        magFilter: 'linear',
        minFilter: 'linear',
        mipmapFilter: 'linear',
        addressModeU: 'repeat',
        addressModeV: 'repeat',
        maxAnisotropy: 8,
      }),
      waveTail,
      waveOrigin: this.#origin,
    };
  }

  update(recorder: Recorder, eye: Vec3, shared: Resources) {
    // In double precision, so that waves stay where they are.
    const origin = WAVE_LENGTHS.flatMap((length) => [
      (eye[0] / length) % 1,
      (eye[2] / length) % 1,
      0,
      0,
    ]);
    this.#device.queue.writeBuffer(this.#origin.buffer, 0, new Float32Array(origin));
    if (this.#begun && eye[1] > HIGHEST) return;

    const all = { ...shared, ...this.#internal };
    const { spectrum, tail, evolve, transform, halve } = this.#kernels;
    const pass = recorder.compute('waves');
    if (!this.#begun) {
      spectrum.dispatch(pass, all, N / 8, N / 8, CASCADES);
      tail.dispatch(pass, all, 1);
      this.#begun = true;
    }
    evolve.dispatch(pass, all, N / 8, N / 8, CASCADES);
    const wavesOut = this.#mips[0] as GPUTextureView;
    for (const line of this.#lines) {
      transform.dispatch(pass, { ...all, ...line, wavesOut }, N, CASCADES);
    }
    for (let i = 1; i < MIPS; i++) {
      const groups = Math.ceil((N >> i) / 8);
      const io = {
        wavesMip: this.#mips[i - 1] as GPUTextureView,
        wavesOut: this.#mips[i] as GPUTextureView,
      };
      halve.dispatch(pass, { ...shared, ...io }, groups, groups, CASCADES);
    }
    pass.end();
  }
}
