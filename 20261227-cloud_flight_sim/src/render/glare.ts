import { createMemory } from '../gpu/memory.ts';
import { ComputeKernel, compiled, RasterPipeline, type Resources } from '../gpu/pass.ts';
import type { Recorder } from '../gpu/recorder.ts';
import { adaptShader, postShader } from '../shaders/index.ts';

const HDR: GPUTextureFormat = 'rgba16float';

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
    this.exposureScale = createMemory(device, 4, GPUBufferUsage.STORAGE);
    device.queue.writeBuffer(this.exposureScale.buffer, 0, new Float32Array([1]));
  }

  /** For all but the first image. */
  async compile() {
    const pass = (fragment: string, blend?: GPUBlendState) =>
      new RasterPipeline(this.#device, postShader, { fragment, targets: [{ format: HDR, blend }] });
    const one = { srcFactor: 'one', dstFactor: 'one' } as const;
    this.#passes = await compiled(this.#device, {
      seed: pass('bloomSeed'),
      down: pass('bloomDown'),
      up: pass('bloomUp', { color: one, alpha: one }),
      adapt: new ComputeKernel(this.#device, adaptShader, 'adapt'),
    });
  }

  /** `levels` are the bloom pyramid, largest first. */
  update(recorder: Recorder, globals: Resources, image: GPUTextureView, levels: GPUTextureView[]) {
    if (!this.#passes) return;
    const { seed, down, up, adapt } = this.#passes;
    const draw = (
      pipeline: RasterPipeline,
      view: GPUTextureView,
      bloomSource: GPUTextureView,
      loadOp: GPULoadOp,
    ) => {
      const pass = recorder.render('bloom levels', {
        colorAttachments: [{ view, loadOp, storeOp: 'store' }],
      });
      pipeline.blit(pass, { ...globals, bloomSource });
      pass.end();
    };
    levels.forEach((level, i) => {
      const source = levels[i - 1];
      draw(source ? down : seed, level, source ?? image, 'clear');
    });
    const pass = recorder.compute('eye adaptation');
    const bloomSource = levels.at(-1) as GPUTextureView;
    adapt.dispatch(pass, { ...globals, bloomSource, adaptation: this.exposureScale }, 1);
    pass.end();
    for (let i = levels.length - 2; i >= 0; i--) {
      draw(up, levels[i] as GPUTextureView, levels[i + 1] as GPUTextureView, 'load');
    }
  }
}
