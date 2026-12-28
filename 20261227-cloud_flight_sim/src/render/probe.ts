import { ComputeKernel, compiled, type Resources } from '../gpu/pass.ts';
import type { Recorder } from '../gpu/recorder.ts';
import type { Vec3 } from '../linear/vec3.ts';
import { probeShader } from '../shaders/index.ts';
import type { Sea } from '../sim/flight.ts';

/** Size of the result. */
const BYTES = 64;

/** Samples the world around one point on the GPU and reads the result back a few frames later. */
export class Probe {
  /** Terrain height in metres; negative below water. */
  ground = -90;
  /** Mean cloud density nearby, in [0, 1]. */
  cloud = 0;
  /** Slope of the climb that clears the land along the present path, a turn included; very negative without any. */
  rise = -100;
  /** The same for the easiest of all turns, at the last moment for a hard pull-up. */
  detour = -100;
  /** Which side of the land ahead is lower, from -1 for the left to 1 for the right. */
  lower = 0;
  /** The sea around the aircraft. */
  sea: Sea = { x: 0, z: 0, height: 0, slope: [0, 0] };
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
    this.#kernel = await compiled(this.#device, kernel);
  }

  /**
   * Samples at a camera-relative point, and ahead of it along `velocity`, for an aircraft that turns to the right
   * at `turn` rad/s, and can accelerate sideways by `agility` m/s². `camera` is its position in the world. Call the
   * returned function after submitting.
   */
  update(
    recorder: Recorder,
    resources: Resources,
    at: Vec3,
    velocity: Vec3,
    turn: number,
    agility: number,
    camera: Vec3,
  ): () => void {
    if (this.#busy || !this.#kernel) return () => {};
    this.#busy = true;
    this.#device.queue.writeBuffer(
      this.#at,
      0,
      new Float32Array([...at, turn, ...velocity, agility]),
    );
    const pass = recorder.compute('height probe');
    this.#kernel.dispatch(pass, { ...resources, ...this.#bindings }, 1);
    pass.end();
    recorder.encoder.copyBufferToBuffer(this.#out, 0, this.#readback, 0, BYTES);
    const [x, z] = [camera[0] + at[0], camera[2] + at[2]];
    return () => {
      void this.#readback.mapAsync(GPUMapMode.READ).then(() => {
        const result = new Float32Array(this.#readback.getMappedRange());
        const [ground = 0, cloud = 0, rise = 0, , height = 0, sx = 0, sz = 0, lower = 0, ...turns] =
          result;
        this.ground = ground;
        this.cloud = cloud;
        this.rise = rise;
        this.detour = Math.min(...turns.slice(0, 7));
        this.lower = lower;
        this.sea = { x, z, height, slope: [sx, sz] };
        this.#readback.unmap();
        this.#busy = false;
      });
    };
  }
}
