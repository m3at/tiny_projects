import { ComputeKernel, pipelinesReady, type Resources } from '../gpu/pass.ts';
import type { Profiler } from '../gpu/profiler.ts';
import { cloudBoundsShader, cloudCoverShader } from '../shaders/index.ts';

type Size = [number, number];

/** Rays per side of a block, and bytes per block, as in cloud_bounds.wgsl. */
const BLOCK = 8;
const STRIDE = 48;
/** Pixels per side of a block, as in cloud_cover.wgsl. */
const COVER_BLOCK = 8;
const WORKGROUP: Size = [8, 4];

const blocks = ([width, height]: Size, side: number): Size => [
  Math.ceil(width / side),
  Math.ceil(height / side),
];

/**
 * Tells the cloud march where the rays of each block of its image cannot meet any cloud, and the
 * surface pass which blocks of its image are hidden behind clouds.
 */
export class CloudBounds {
  readonly #device: GPUDevice;
  #kernels?: { bounds: ComputeKernel; cover: ComputeKernel };
  #sizes: { bounds: Size; cover: Size } = { bounds: [0, 0], cover: [0, 0] };
  #views?: { cloudBounds: GPUBufferBinding; cloudCover: GPUBufferBinding };

  constructor(device: GPUDevice) {
    this.#device = device;
  }

  /** Separate from the constructor because the first images can do without, just take longer. */
  async compile() {
    const kernels = {
      bounds: new ComputeKernel(this.#device, cloudBoundsShader, 'boundClouds'),
      cover: new ComputeKernel(this.#device, cloudCoverShader, 'coverSurface'),
    };
    await pipelinesReady(this.#device);
    this.#kernels = kernels;
  }

  /** Starts over for a march and a surface pass at the given resolutions. */
  resize(march: Size, surface: Size) {
    this.#sizes = { bounds: blocks(march, BLOCK), cover: blocks(surface, COVER_BLOCK) };
    this.#views?.cloudBounds.buffer.destroy();
    this.#views?.cloudCover.buffer.destroy();
    // All zeros, which rules out and hides nothing.
    const allocate = (label: string, [columns, rows]: Size, stride: number) => ({
      buffer: this.#device.createBuffer({
        label,
        size: columns * rows * stride,
        usage: GPUBufferUsage.STORAGE,
      }),
    });
    this.#views = {
      cloudBounds: allocate('cloud bounds', this.#sizes.bounds, STRIDE),
      cloudCover: allocate('cloud cover', this.#sizes.cover, 4),
    };
  }

  get views(): Resources {
    return this.#views ?? {};
  }

  /** `resources` include the clouds of the previous frame. */
  update(encoder: GPUCommandEncoder, resources: Resources, profiler: Profiler) {
    if (!this.#kernels || !this.#views) return;
    const { cloudBounds: boundsOut, cloudCover: coverOut } = this.#views;
    const all = { ...resources, boundsOut, coverOut };
    const pass = encoder.beginComputePass(profiler.mark('cloud bounds'));
    for (const name of ['bounds', 'cover'] as const) {
      const [columns, rows] = this.#sizes[name];
      this.#kernels[name].dispatch(
        pass,
        all,
        Math.ceil(columns / WORKGROUP[0]),
        Math.ceil(rows / WORKGROUP[1]),
      );
    }
    pass.end();
  }
}
