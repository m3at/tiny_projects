/**
 * Bookkeeping for toroidal clipmaps: nested levels around the camera, each covering twice the
 * extent of the last with the same number of bricks. A brick's slot depends only on its world
 * coordinates, so moving the camera replaces the bricks that enter and leaves the rest alone.
 */

import { createMemory } from '../gpu/memory.ts';

/** Camera coordinates wrap here to stay precise in f32; shader textures repeat within it. */
export const WORLD_WRAP = 131072;

/** Bricks along each side of a level. */
export const SIDE = 16;
export const BRICKS_PER_LEVEL = SIDE * SIDE;
/** Bytes per brick in the `bricks` storage buffer (see brick.wgsl). */
const STRIDE = 16;
const SLOT_SIZE = BRICKS_PER_LEVEL * STRIDE;
/** Most bricks to work on at once. */
const PORTION = 64;

type Place = { x: number; z: number };
type Brick = Place & { level: number };

const wrap = (n: number) => ((n % SIDE) + SIDE) % SIDE;

/** Toroidal slot a brick occupies in its level. */
export const brickSlot = ({ x, z }: Place) => wrap(z) * SIDE + wrap(x);

/** The bricks of a level that belong around a position, or every nth of them, for bricks `size` metres wide. */
export function wantedBricks(x: number, z: number, size: number, first = 0, every = 1): Place[] {
  const x0 = Math.round(x / size) - SIDE / 2;
  const z0 = Math.round(z / size) - SIDE / 2;
  return Array.from({ length: BRICKS_PER_LEVEL / every }, (_, k) => {
    const i = first + k * every;
    return { x: x0 + (i % SIDE), z: z0 + Math.floor(i / SIDE) };
  });
}

export class Clipmap {
  readonly #brickSize: number;
  readonly #resident: string[][];
  /** Where each level was last centred when it had all its bricks. */
  #complete: (string | undefined)[] = [];

  /** `brickSize` is the width in metres of a brick in the finest level. */
  constructor(levels: number, brickSize: number) {
    this.#brickSize = brickSize;
    this.#resident = Array.from({ length: levels }, () => []);
  }

  /** Marks every brick stale. */
  invalidate() {
    for (const level of this.#resident) level.length = 0;
    this.#complete = [];
  }

  /** Every nth brick of each level, whether it is there or not. */
  every(n: number, x: number, z: number, first: number): Brick[][] {
    return this.#resident.map((_, level) =>
      wantedBricks(x, z, this.#brickSize * 2 ** level, first, n).map((b) => ({ ...b, level })),
    );
  }

  /** Claims up to `budget` missing bricks per level, nearest first, for the caller to fill. */
  advance(x: number, z: number, budget: number): Brick[][] {
    return this.#resident.map((resident, level) => {
      const size = this.#brickSize * 2 ** level;
      const centre = `${Math.round(x / size)},${Math.round(z / size)}`;
      if (this.#complete[level] === centre) return [];
      const distance = (b: Place) => Math.hypot((b.x + 0.5) * size - x, (b.z + 0.5) * size - z);
      const missing = wantedBricks(x, z, size)
        .filter((b) => resident[brickSlot(b)] !== `${b.x},${b.z}`)
        .sort((a, b) => distance(a) - distance(b));
      const batch = missing.slice(0, budget);
      this.#complete[level] = missing.length > budget ? undefined : centre;
      for (const b of batch) resident[brickSlot(b)] = `${b.x},${b.z}`;
      return batch.map((b) => ({ ...b, level }));
    });
  }
}

/** GPU side of a list of bricks, with bindable ranges of a portion each per level. */
export class BrickBuffer {
  readonly #slots: GPUBufferBinding[][];
  readonly #device: GPUDevice;
  readonly #buffer: GPUBuffer;

  constructor(device: GPUDevice, levels: number) {
    this.#device = device;
    this.#buffer = createMemory(device, levels * SLOT_SIZE, GPUBufferUsage.STORAGE).buffer;
    this.#slots = Array.from({ length: levels }, (_, level) =>
      Array.from({ length: BRICKS_PER_LEVEL / PORTION }, (_, i) => ({
        buffer: this.#buffer,
        offset: level * SLOT_SIZE + i * PORTION * STRIDE,
        size: PORTION * STRIDE,
      })),
    );
  }

  /** Uploads batches of bricks, as many as there are levels at most, and visits one portion after the other. */
  upload(
    batches: Brick[][],
    visit: (count: number, bricks: GPUBufferBinding, batch: number) => void,
  ) {
    batches.forEach((batch, i) => {
      if (batch.length === 0) return;
      const data = new Int32Array(batch.flatMap((b) => [b.x, b.z, b.level, 0]));
      this.#device.queue.writeBuffer(this.#buffer, i * SLOT_SIZE, data);
      this.#slots[i]?.forEach((slot, portion) => {
        const count = Math.min(batch.length - portion * PORTION, PORTION);
        if (count > 0) visit(count, slot, i);
      });
    });
  }
}
