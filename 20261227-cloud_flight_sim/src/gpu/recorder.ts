import { type Part, submit } from './work.ts';

const CAPACITY = 64;
/** Caps one-off work in the averages. */
const OUTLIER_MS = 12;

/** Records passes, and measures their time on the GPU, smoothed over many frames, where that is supported. */
export class Recorder {
  readonly timings = new Map<string, number>();
  /** Leaves out frames that are not like others, such as the first after a camera cut. */
  paused = false;
  encoder: GPUCommandEncoder;
  readonly #device: GPUDevice;
  readonly #queries?: GPUQuerySet;
  readonly #resolved?: GPUBuffer;
  readonly #pool: GPUBuffer[] = [];
  #labels: string[] = [];

  constructor(device: GPUDevice) {
    this.#device = device;
    this.encoder = device.createCommandEncoder();
    if (!device.features.has('timestamp-query')) return;
    this.#queries = device.createQuerySet({ type: 'timestamp', count: CAPACITY * 2 });
    this.#resolved = device.createBuffer({
      size: CAPACITY * 16,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
  }

  /** GPU time per frame in milliseconds. */
  total() {
    return [...this.timings.values()].reduce((a, b) => a + b, 0);
  }

  /** Begins a pass that is measured under a name, see `submit`. */
  compute(name: string) {
    return this.encoder.beginComputePass(this.#mark(name));
  }

  /** Computes something in one pass, or with `apart` in parts that are submitted one by one, as `bake` does. */
  computeAll(name: string, parts: Part[], apart: boolean) {
    for (const group of apart ? parts.map((part) => [part]) : [parts]) {
      const pass = this.compute(name);
      for (const record of group) record(pass);
      pass.end();
      if (apart) this.submit(name);
    }
  }

  /** Begins a pass that draws. */
  render(name: string, descriptor: GPURenderPassDescriptor) {
    return this.encoder.beginRenderPass({ ...descriptor, ...this.#mark(name) });
  }

  /** Timestamp writes to spread into a pass descriptor. */
  #mark(label: string): { timestampWrites?: GPUComputePassTimestampWrites } {
    if (!this.#queries || this.paused || this.#labels.length >= CAPACITY) return {};
    const i = this.#labels.push(label) - 1;
    return {
      timestampWrites: {
        querySet: this.#queries,
        beginningOfPassWriteIndex: i * 2,
        endOfPassWriteIndex: i * 2 + 1,
      },
    };
  }

  /** Submits the passes so far. */
  submit(name = 'image') {
    const read = this.#resolve();
    submit(this.#device, this.encoder, name);
    this.encoder = this.#device.createCommandEncoder();
    read();
  }

  /** Records the query readback; call the returned function after submitting. */
  #resolve(): () => void {
    const { encoder } = this;
    const labels = this.#labels;
    this.#labels = [];
    if (!this.#queries || !this.#resolved || labels.length === 0) return () => {};
    const readback =
      this.#pool.pop() ??
      this.#device.createBuffer({
        size: CAPACITY * 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    encoder.resolveQuerySet(this.#queries, 0, labels.length * 2, this.#resolved, 0);
    encoder.copyBufferToBuffer(this.#resolved, 0, readback, 0, labels.length * 16);
    return () => {
      void readback.mapAsync(GPUMapMode.READ).then(() => {
        const t = new BigInt64Array(readback.getMappedRange());
        const frame = new Map<string, number>();
        // Apple GPUs overlap passes, so charge each one only for the time it adds to the frame.
        let frontier = t[0] ?? 0n;
        labels.forEach((label, i) => {
          const begin = t[i * 2] ?? 0n;
          const end = t[i * 2 + 1] ?? 0n;
          const ms = Number(end - (begin > frontier ? begin : frontier)) / 1e6;
          frame.set(label, (frame.get(label) ?? 0) + Math.max(ms, 0));
          if (end > frontier) frontier = end;
        });
        // Passes that only run now and then count as free in the frames without them.
        for (const label of new Set([...this.timings.keys(), ...frame.keys()])) {
          const ms = Math.min(frame.get(label) ?? 0, OUTLIER_MS);
          this.timings.set(label, (this.timings.get(label) ?? ms) * 0.95 + ms * 0.05);
        }
        readback.unmap();
        this.#pool.push(readback);
      });
    };
  }
}
