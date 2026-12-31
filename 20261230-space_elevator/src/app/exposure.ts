import { createMemory } from '../gpu/memory.ts';
import type { ComputeKernel, Resources } from '../gpu/pass.ts';
import type { Recorder } from '../gpu/recorder.ts';
import { clamp, ramp } from '../math.ts';

const BINS = 64;
/** Where the bright parts and the middle of the subject go, in stops of light on the display's scale. */
const WHITE = 0.5;
const GREY = -1.9;
/** Stops less for a subject that is all alone in space. */
const SPACE = 1.7;
/** Stops from the brightest parts down to what still belongs to the subject. */
const SUBJECT = 7;
/** Share of the darkness that stays, so that dusk looks like dusk. */
const DUSK = 0.1;
/** Of the exposure as a power of two. By night, more would show nothing but noise. */
const LIMITS = [-4, 17.5] as const;

/** Exposes like a camera whose operator protects the highlights but wants to see into the shade. */
export class Exposure {
  /** Set by the film: stops above what the meter says. */
  bias = 0;
  /** Fixes the exposure at this power of two. */
  fixed?: number;
  /** Seconds that the eye takes to get used to most of a change. */
  pace = 1.2;
  stops = 0;
  #target = 0;
  #busy = false;
  /** Exposures of images whose histogram is being read. */
  #measured = 0;
  #age = 0;
  readonly #histogram: GPUBufferBinding;
  readonly #readback: GPUBuffer;

  constructor(device: GPUDevice) {
    this.#histogram = createMemory(
      device,
      BINS * 4,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    );
    this.#readback = device.createBuffer({
      size: BINS * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  }

  /** The factor for the next image. */
  update(dt: number, cut: boolean) {
    if (cut) this.#age = 0;
    this.#age += dt;
    if (this.fixed !== undefined) {
      this.stops = this.fixed;
    } else {
      // Right after a cut there is nothing to get used to.
      const pace = this.#age < 0.4 ? 0.03 : this.pace;
      this.stops += (this.#target - this.stops) * (1 - Math.exp(-dt / pace));
    }
    return 2 ** this.stops;
  }

  measure(recorder: Recorder, meter: ComputeKernel, resources: Resources) {
    if (this.#busy) return;
    this.#measured = this.stops;
    recorder.encoder.clearBuffer(this.#histogram.buffer);
    const pass = recorder.compute('meter');
    meter.dispatch(pass, { ...resources, histogram: this.#histogram }, 16, 10);
    pass.end();
    recorder.encoder.copyBufferToBuffer(this.#histogram.buffer, 0, this.#readback, 0, BINS * 4);
  }

  /** To be called once the image is submitted. */
  read() {
    if (this.#busy) return;
    this.#busy = true;
    const measured = this.#measured;
    this.#readback.mapAsync(GPUMapMode.READ).then(
      () => {
        const bins = new Uint32Array(this.#readback.getMappedRange().slice(0));
        this.#readback.unmap();
        this.#busy = false;
        const wanted = measured + this.#correction(bins) + this.bias;
        this.#target = clamp(wanted - DUSK * Math.max(wanted - 1, 0), ...LIMITS);
      },
      () => {},
    );
  }

  /** Stops by which the image is too dark. */
  #correction(bins: Uint32Array) {
    const total = bins.reduce((a, b) => a + b, 0);
    if (!total) return 0;
    const stopsOf = (bin: number) => (bin + 0.5 - 40) / 2;
    /** The brightness below which a share of what lies above `from` is. */
    const level = (share: number, from = 0) => {
      const counted = bins.reduce((sum, n, i) => sum + (i >= from ? n : 0), 0);
      let sum = 0;
      for (let i = from; i < BINS; i++) {
        sum += bins[i] as number;
        if (sum >= counted * share) return i;
      }
      return BINS - 1;
    };
    // Black space does not count, or it would blow out everything in front of it.
    const subject = Math.max(level(0.993) - SUBJECT * 2, 0);
    const bright = stopsOf(level(0.965, subject));
    const middle = stopsOf(level(0.5, subject));
    // In sunlight, what stands before black space looks right a good deal darker than what fills the picture.
    const space = bins.reduce((sum, n, i) => sum + (i < subject ? n : 0), 0) / total;
    const contrast = SPACE * space * ramp(7, 3, this.#measured);
    return Math.min(WHITE - bright, GREY - middle) - contrast;
  }
}
