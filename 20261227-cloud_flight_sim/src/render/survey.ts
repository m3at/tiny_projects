import type { ComputeKernel, Resources } from '../gpu/pass.ts';
import { submit } from '../gpu/work.ts';

const CAPACITY = 4096;
/** Mirrors terrain_generate.wgsl. */
const SURVEY = 99;
/** Bytes per point, which takes the form of a brick. */
const POINT = 16;

export type Heights = (points: [number, number][]) => Promise<Float32Array>;

/** Asks the GPU for the height of the islands, which only it knows, at world positions. */
export class Survey {
  readonly #device: GPUDevice;
  readonly #points: GPUBuffer;
  readonly #heights: GPUBuffer;
  readonly #generate: ComputeKernel;
  readonly #resources: Resources;
  #queue: Promise<unknown> = Promise.resolve();

  constructor(device: GPUDevice, generate: ComputeKernel, resources: Resources) {
    this.#device = device;
    this.#generate = generate;
    const { STORAGE, COPY_DST, COPY_SRC } = GPUBufferUsage;
    this.#points = device.createBuffer({ size: CAPACITY * POINT, usage: STORAGE | COPY_DST });
    this.#heights = device.createBuffer({ size: CAPACITY * 4, usage: STORAGE | COPY_SRC });
    this.#resources = {
      ...resources,
      bricks: { buffer: this.#points },
      raw: { buffer: this.#heights },
    };
  }

  /** Heights in metres, negative below the sea, for up to 4096 points. */
  readonly heights: Heights = (points) => {
    const result = this.#queue.then(() => this.#measure(points));
    this.#queue = result;
    return result;
  };

  async #measure(points: [number, number][]) {
    if (points.length === 0) return new Float32Array();
    const device = this.#device;
    const size = points.length * 4;
    const staging = new DataView(new ArrayBuffer(points.length * POINT));
    points.forEach(([x, z], i) => {
      staging.setFloat32(i * POINT, x, true);
      staging.setFloat32(i * POINT + 4, z, true);
      staging.setUint32(i * POINT + 8, SURVEY, true);
    });
    device.queue.writeBuffer(this.#points, 0, staging.buffer);
    const readback = device.createBuffer({
      size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    this.#generate.dispatch(pass, this.#resources, Math.ceil(points.length / 64));
    pass.end();
    encoder.copyBufferToBuffer(this.#heights, 0, readback, 0, size);
    submit(device, encoder, 'survey');
    await readback.mapAsync(GPUMapMode.READ);
    const heights = new Float32Array(readback.getMappedRange()).slice();
    readback.destroy();
    return heights;
  }
}
