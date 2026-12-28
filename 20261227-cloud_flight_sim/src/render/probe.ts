import { ComputeKernel, pipelinesReady, type Resources } from '../gpu/pass.ts';
import type { Vec3 } from '../linear/vec3.ts';
import { probeShader } from '../shaders/index.ts';

/** Size of the result. */
const BYTES = 16;

/** Samples the world around one point on the GPU and reads the result back a few frames later. */
export class Probe {
  /** Terrain height in metres; negative below water. */
  ground = -90;
  /** Mean cloud density nearby, in [0, 1]. */
  cloud = 0;
  /** Slope of the steepest climb needed to clear the land ahead; very negative without any. */
  rise = -100;
  /** The same for the easiest way out, turns included, at the last moment for a hard pull-up. */
  detour = -100;
  readonly #device: GPUDevice;
  readonly #at: GPUBuffer;
  readonly #out: GPUBuffer;
  readonly #bindings: Resources;
  readonly #readback: GPUBuffer;
  #kernel?: ComputeKernel;
  #busy = false;

  constructor(device: GPUDevice) {
    this.#device = device;
    const buffer = (usage: number, size = BYTES) => device.createBuffer({ size, usage });
    this.#at = buffer(GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 32);
    this.#out = buffer(GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    this.#bindings = { probeAt: { buffer: this.#at }, probeOut: { buffer: this.#out } };
    this.#readback = buffer(GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
  }

  /** For all but the first image. */
  async compile() {
    const kernel = new ComputeKernel(this.#device, probeShader, 'probeMain');
    await pipelinesReady(this.#device);
    this.#kernel = kernel;
  }

  /**
   * Samples at a camera-relative point, and ahead of it along `velocity`, for an aircraft that can
   * accelerate sideways by `agility` m/s². Call the returned function after submitting.
   */
  update(
    encoder: GPUCommandEncoder,
    resources: Resources,
    at: Vec3,
    velocity: Vec3,
    agility: number,
  ): () => void {
    if (this.#busy || !this.#kernel) return () => {};
    this.#busy = true;
    this.#device.queue.writeBuffer(this.#at, 0, new Float32Array([...at, 0, ...velocity, agility]));
    const pass = encoder.beginComputePass();
    this.#kernel.dispatch(pass, { ...resources, ...this.#bindings }, 1);
    pass.end();
    encoder.copyBufferToBuffer(this.#out, 0, this.#readback, 0, BYTES);
    return () => {
      void this.#readback.mapAsync(GPUMapMode.READ).then(() => {
        const result = new Float32Array(this.#readback.getMappedRange());
        const [ground = 0, cloud = 0, rise = 0, detour = 0] = result;
        this.ground = ground;
        this.cloud = cloud;
        this.rise = rise;
        this.detour = detour;
        this.#readback.unmap();
        this.#busy = false;
      });
    };
  }
}
