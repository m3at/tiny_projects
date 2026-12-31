import { createStorageTexture } from '../gpu/memory.ts';
import { ComputeKernel, type Resources } from '../gpu/pass.ts';

/** Finds how far the air is clear around each cell of a grid, see clearance.wgsl. */
export class Clearance {
  readonly #device: GPUDevice;
  readonly #size: readonly [number, number, number];
  readonly #mark: ComputeKernel;
  readonly #searches: ComputeKernel[];
  readonly #spare: GPUTexture;

  /** `mark` is the kernel of `source` that writes 0 to `clearOut` where a cell has clouds, and `NOTHING` elsewhere. */
  constructor(
    device: GPUDevice,
    source: string,
    mark: string,
    size: readonly [number, number, number],
  ) {
    this.#device = device;
    this.#size = size;
    this.#mark = new ComputeKernel(device, source, mark);
    const searches = ['clearRows', 'clearAcross', 'clearColumns'].slice(0, size[2] > 1 ? 3 : 2);
    this.#searches = searches.map((entry) => new ComputeKernel(device, source, entry));
    this.#spare = this.grid();
  }

  /** For the squared distances in cells. */
  grid() {
    return createStorageTexture(this.#device, this.#size, { dimension: '3d', format: 'r32float' });
  }

  find(pass: GPUComputePassEncoder, shared: Resources, grid: GPUTexture) {
    const [x, y, z] = this.#size;
    const groups = [Math.ceil(x / 8), Math.ceil(y / 8), z] as const;
    // To and fro, so that the last search ends in the grid.
    const views = [grid, this.#spare].map((texture) => texture.createView());
    const view = (step: number) => views[(this.#searches.length - step) % 2] as GPUTextureView;
    this.#mark.dispatch(pass, { ...shared, clearOut: view(0) }, ...groups);
    this.#searches.forEach((search, i) => {
      search.dispatch(pass, { clearFrom: view(i), clearOut: view(i + 1) }, ...groups);
    });
  }

  destroy() {
    this.#spare.destroy();
  }
}
