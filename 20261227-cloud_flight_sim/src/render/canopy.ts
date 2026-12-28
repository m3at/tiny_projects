import { uniformData } from '../gpu/layout.ts';
import { OVER, pipelinesReady, RasterPipeline, type Resources } from '../gpu/pass.ts';
import type { Vec3 } from '../linear/vec3.ts';
import { canopyShader } from '../shaders/index.ts';

/** Drops on a canopy that is wet all over, most of them out of view. */
const DROPS = 3000;
/** Seconds for the canopy to get wet, and to dry. */
const SOAK = 0.5;
const DRY = 0.8;

/** Raindrops on the canopy, for the view from inside. */
export class Canopy {
  readonly #device: GPUDevice;
  readonly #format: GPUTextureFormat;
  readonly #uniform = uniformData(canopyShader, 'canopy');
  readonly #buffer: GPUBuffer;
  readonly #resources: Resources;
  #drops?: RasterPipeline;
  /** From 0 to 1. */
  #wet = 0;

  constructor(device: GPUDevice, format: GPUTextureFormat) {
    this.#device = device;
    this.#format = format;
    this.#buffer = device.createBuffer({
      size: this.#uniform.buffer.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.#resources = { canopy: { buffer: this.#buffer } };
  }

  /** For all but the first image. */
  async compile() {
    const drops = new RasterPipeline(this.#device, canopyShader, {
      vertex: 'dropVertex',
      fragment: 'dropFragment',
      targets: [{ format: this.#format, blend: OVER }],
      primitive: { topology: 'triangle-strip' },
    });
    await pipelinesReady(this.#device);
    this.#drops = drops;
  }

  /** `rain` and `cloud` are how much of either there is around the aircraft, from 0 to 1. */
  update(rain: number, cloud: number, dt: number) {
    const wetting = Math.min(Math.max(1.5 * rain, 1.2 * cloud), 1);
    this.#wet += (wetting - this.#wet) * (1 - Math.exp(-dt / (wetting > this.#wet ? SOAK : DRY)));
  }

  /** Draws over the finished image, while there is any rain. */
  draw(
    pass: GPURenderPassEncoder,
    resources: Resources,
    axes: { right: Vec3; up: Vec3; forward: Vec3 },
    speed: number,
  ) {
    const drops = Math.floor(DROPS * this.#wet);
    if (!this.#drops || drops < 10) return;
    const { right, up, forward } = axes;
    this.#uniform.set({ right, up, forward, drops, wind: speed / 100 });
    this.#device.queue.writeBuffer(this.#buffer, 0, this.#uniform.buffer);
    this.#drops.bind(pass, { ...resources, ...this.#resources });
    pass.draw(4, drops);
  }
}
