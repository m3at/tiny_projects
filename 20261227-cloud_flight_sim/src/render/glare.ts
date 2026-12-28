import { ComputeKernel, pipelinesReady, RasterPipeline, type Resources } from '../gpu/pass.ts';
import type { Profiler } from '../gpu/profiler.ts';
import { adaptShader, postShader } from '../shaders/index.ts';

const HDR: GPUTextureFormat = 'rgba16float';
/** From a quarter of the resolution downwards. */
const LEVELS = 5;

/** Bloom, and the eye adaptation that is measured on its smallest level. */
export class Glare {
  /** Exposure factor; neutral until the first measurement. */
  readonly exposureScale: GPUBufferBinding;
  readonly #device: GPUDevice;
  #passes?: {
    seed: RasterPipeline;
    down: RasterPipeline;
    up: RasterPipeline;
    adapt: ComputeKernel;
  };

  constructor(device: GPUDevice) {
    this.#device = device;
    const buffer = device.createBuffer({
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(buffer, 0, new Float32Array([1]));
    this.exposureScale = { buffer };
  }

  /** For all but the first image. */
  async compile() {
    const pass = (fragment: string, blend?: GPUBlendState) =>
      new RasterPipeline(this.#device, postShader, { fragment, targets: [{ format: HDR, blend }] });
    const one = { srcFactor: 'one', dstFactor: 'one' } as const;
    const seed = pass('bloomSeed');
    const down = pass('bloomDown');
    const up = pass('bloomUp', { color: one, alpha: one });
    const adapt = new ComputeKernel(this.#device, adaptShader, 'adapt');
    await pipelinesReady(this.#device);
    this.#passes = { seed, down, up, adapt };
  }

  /** The bloom pyramid for an image of the given size, largest level first. */
  createLevels([width, height]: [number, number]): GPUTexture[] {
    return Array.from({ length: LEVELS }, (_, i) =>
      this.#device.createTexture({
        label: `bloom ${i}`,
        size: [Math.ceil(width / 2 ** (i + 2)), Math.ceil(height / 2 ** (i + 2))],
        format: HDR,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      }),
    );
  }

  update(
    encoder: GPUCommandEncoder,
    globals: Resources,
    image: GPUTextureView,
    levels: GPUTextureView[],
    profiler: Profiler,
  ) {
    if (!this.#passes) return;
    const { seed, down, up, adapt } = this.#passes;
    const draw = (
      pipeline: RasterPipeline,
      view: GPUTextureView,
      bloomSource: GPUTextureView,
      loadOp: GPULoadOp,
    ) => {
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view, loadOp, storeOp: 'store' }],
        ...profiler.mark('bloom'),
      });
      pipeline.blit(pass, { ...globals, bloomSource });
      pass.end();
    };
    levels.forEach((level, i) => {
      const source = levels[i - 1];
      draw(source ? down : seed, level, source ?? image, 'clear');
    });
    const pass = encoder.beginComputePass(profiler.mark('bloom'));
    const bloomSource = levels.at(-1) as GPUTextureView;
    adapt.dispatch(pass, { ...globals, bloomSource, adaptation: this.exposureScale }, 1);
    pass.end();
    for (let i = levels.length - 2; i >= 0; i--) {
      draw(up, levels[i] as GPUTextureView, levels[i + 1] as GPUTextureView, 'load');
    }
  }
}
