import { clamp } from '../math.ts';
import type { Renderer } from '../renderer.ts';

/** Most pixels of the display that are drawn; a browser enlarges the rest well enough. */
const MOST_PIXELS = 2.4e6;
const SCALES = [0.4, 0.47, 0.55, 0.64, 0.75];
/** Seconds between images from which one is late, on a display of 60 Hz. */
const LATE = 0.0205;
/** Share of late images that is too much, and one so small that more detail is worth a try. */
const TOO_MANY = 0.06;
const FEW = 0.004;
/** Milliseconds of the graphics card above which there is no use in trying. */
const FULL = 13.5;
/** Seconds between two changes, and until a level that was too much gets another chance. That doubles every time. */
const PATIENCE = 3;
const GRUDGE = 40;

/**
 * Finds the resolution of the backdrop that the graphics card keeps up with. How long it takes says little, as many
 * lower their clock until the work just fits. Whether images come late says it all.
 */
export class Quality {
  #level = 3;
  #late = 0;
  #settled = 0;
  /** At first, more than this is not worth the risk of late images right at the beginning. */
  #highest = this.#level;
  #sinceTrouble = 0;
  #grudge = GRUDGE;
  /** Whether the last change was upwards, which is given up as soon as it turns out to be too much. */
  #trying = false;

  /** The scale for the next image, `dt` seconds after the last, which took the graphics card `ms`, if that is known. */
  update(dt: number, ms: number) {
    this.#late += ((dt > LATE ? 1 : 0) - this.#late) * 0.015;
    this.#settled += dt;
    this.#sinceTrouble += dt;
    if (this.#sinceTrouble > this.#grudge) this.#highest = SCALES.length - 1;
    const failed = this.#trying && this.#late > TOO_MANY;
    if (this.#settled < PATIENCE && !failed) return this.scale;
    if (this.#late > TOO_MANY && this.#level > 0) {
      if (failed) this.#grudge *= 2;
      this.#change(-1);
      this.#highest = this.#level;
      this.#sinceTrouble = 0;
    } else if (this.#late < FEW && ms < FULL && this.#level < this.#highest) {
      this.#change(1);
    }
    return this.scale;
  }

  get scale() {
    return SCALES[this.#level] as number;
  }

  #change(by: -1 | 1) {
    this.#level = clamp(this.#level + by, 0, SCALES.length - 1);
    this.#trying = by > 0;
    this.#settled = 0;
    this.#late = FEW;
  }
}

const quality = new Quality();

/** Sizes the canvas, and the backdrop by how well the graphics card keeps up. */
export function fitQuality(canvas: HTMLCanvasElement, renderer: Renderer, dt: number) {
  const ratio = Math.min(devicePixelRatio, 2);
  const [width, height] = [innerWidth * ratio, innerHeight * ratio];
  const share = Math.min(1, Math.sqrt(MOST_PIXELS / (width * height)));
  const size = [width, height].map((n) => Math.max(Math.round(n * share), 16)) as [number, number];
  if (canvas.width !== size[0] || canvas.height !== size[1]) [canvas.width, canvas.height] = size;
  renderer.backdropScale = quality.update(dt, renderer.recorder.total());
}
