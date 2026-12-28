import type { Resources } from '../gpu/pass.ts';
import type { Profiler } from '../gpu/profiler.ts';
import type { Vec3 } from '../linear/vec3.ts';
import { WAVE_LENGTHS } from '../shaders/index.ts';
import type { LayerKernels } from './resources.ts';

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
  readonly #origin: GPUBuffer;
  #windSpeed = -1;

  constructor(device: GPUDevice, kernels: LayerKernels) {
    this.#device = device;
    this.#kernels = kernels;
    const texture = device.createTexture({
      label: 'waves',
      size: [N, N, CASCADES],
      format: 'rgba16float',
      mipLevelCount: MIPS,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.#mips = Array.from({ length: MIPS }, (_, baseMipLevel) =>
      texture.createView({ dimension: '2d-array', baseMipLevel, mipLevelCount: 1 }),
    );
    const storage = (size: number) => ({
      buffer: device.createBuffer({ size, usage: GPUBufferUsage.STORAGE }),
    });
    const bytes = N * N * CASCADES * 16;
    const tail = storage(32 * 4);
    this.#internal = { spectrum: storage(bytes), field: storage(bytes), waveInfoOut: tail };
    const uniform = (size: number) =>
      device.createBuffer({ size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.#origin = uniform(48);
    const strides = (along: number, apart: number) => {
      const buffer = uniform(8);
      device.queue.writeBuffer(buffer, 0, new Uint32Array([along, apart]));
      return { buffer };
    };
    this.#rows = strides(1, N);
    this.#columns = strides(N, 1);
    this.views = {
      waves: texture.createView({ dimension: '2d-array' }),
      waveTail: tail,
      waveOrigin: { buffer: this.#origin },
    };
  }

  update(
    encoder: GPUCommandEncoder,
    globals: Resources,
    camera: Vec3,
    windSpeed: number,
    profiler: Profiler,
  ) {
    // Tile offsets are reduced in double precision so waves stay put far from the origin.
    const origin = WAVE_LENGTHS.flatMap((length) => [
      (camera[0] / length) % 1,
      (camera[2] / length) % 1,
      0,
      0,
    ]);
    this.#device.queue.writeBuffer(this.#origin, 0, new Float32Array(origin));

    const resources = { ...globals, ...this.#internal };
    const pass = encoder.beginComputePass(profiler.mark('ocean waves'));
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
