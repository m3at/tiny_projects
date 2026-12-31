import { Uniform } from '../gpu/layout.ts';
import { createStorageTexture } from '../gpu/memory.ts';
import { ComputeKernel, forgetGroups, type Resources } from '../gpu/pass.ts';
import type { Recorder } from '../gpu/recorder.ts';
import { dot, normalize, type Vec3 } from '../linear/vec3.ts';
import { EARTH_RADIUS } from '../sim/earth.ts';
import { sunAndMoon } from '../sim/sky.ts';
import type { World } from '../world.ts';
import { Clearance } from './clearance.ts';
import { CALM_UNTIL } from './heroes.ts';

/** Slices of each level for one voxel across, as in cumulus.wgsl. */
const SLICES = [0.625, 0.34375, 0.125] as const;
const TILES = 4;
/** Cells that tell how far the air is clear, as in cumulus_bake.wgsl. */
const CLEAR_CELLS = [128, 128, 16] as const;
/** Slices of the light with each image, for clouds that are made ahead. */
const AHEAD = 5;
/** Images that it takes to renew the light volume while the sun moves, from nearby and from above the air. */
const CYCLES = [10, 40] as const;
/** Lowest that light comes in from, as a sine. Before sunrise, it is the glow along the horizon. */
const LOWEST = 0.05;
/** Metres. From higher up, these clouds are not shown, see `cumulusShare`. */
const HIGHEST = 9.2e4;

/** Clouds, and the light that reaches into them. */
type Volumes = {
  /** Which of the two skies of heroes.ts it has. */
  grown: number;
  field: GPUTexture;
  light: GPUTexture;
  clear: GPUTexture;
  resources: Resources;
  towards: Vec3;
  /** Parts that are modelled, and slices that are lit for the current direction. */
  parts: number;
  slices: number;
};

/**
 * The clouds around the anchor as volumes, see cumulus.wgsl. When the film is about to cut to a sky with other clouds,
 * those are made ahead in volumes of their own, a little with each image.
 */
export class Cumulus {
  resources: Resources;
  readonly #device: GPUDevice;
  readonly #model: ComputeKernel;
  readonly #shade: ComputeKernel;
  readonly #clearance: Clearance;
  readonly #slab: Uniform;
  readonly #size: number;
  readonly #slices: number[];
  /** Slices of the light. */
  readonly #depth: number;
  readonly #slabs: GPUBufferBinding[];
  /** The same for parts of the field. */
  readonly #parts: GPUBufferBinding[];
  #shown: Volumes;
  #next?: Volumes;

  constructor(device: GPUDevice, source: string, size: number) {
    this.#device = device;
    this.#size = size;
    this.#slices = SLICES.map((share) => share * size);
    this.#depth = this.#slices.reduce((a, b) => a + b, 0) / 2;
    this.#model = new ComputeKernel(device, source, 'cumulusMain');
    this.#shade = new ComputeKernel(device, source, 'cumulusLightMain');
    this.#clearance = new Clearance(device, source, 'cumulusMark', CLEAR_CELLS);
    this.#slab = new Uniform(device, source, 'Slab');
    this.#parts = Array.from({ length: SLICES.length * TILES ** 2 }, () => this.#slab.another());
    this.#slabs = Array.from({ length: this.#depth }, () => this.#slab.another());
    this.#shown = this.#volumes(0);
    this.resources = this.#shown.resources;
  }

  #volumes(grown: number): Volumes {
    const [size, depth] = [this.#size, this.#depth];
    const volume = (extent: number[], format: GPUTextureFormat) =>
      createStorageTexture(this.#device, extent, { dimension: '3d', format });
    const field = volume([size, size, depth * 2], 'rgba8unorm');
    const light = volume([size / 2, size / 2, depth], 'rgba16float');
    const clear = this.#clearance.grid();
    const resources = {
      cumulusField: field.createView(),
      cumulusLight: light.createView(),
      cumulusClear: clear.createView(),
    };
    return { grown, field, light, clear, resources, towards: [0, 0, 0], parts: 0, slices: 0 };
  }

  /** Follows the sun or, late at night, the moon. `shared` has samplers and noise. */
  update(recorder: Recorder, world: World, shared: Resources) {
    const { sun, moon, cut, view, days, soon } = world;
    const grown = grownAt(days);
    // At a cut of the film, or when a visitor chooses another hour.
    if (grown !== this.#shown.grown) {
      if (this.#next?.grown === grown) this.#swap();
      else {
        this.#shown.grown = grown;
        this.#shown.parts = 0;
        this.#shown.towards = [0, 0, 0];
      }
    }
    const shown = this.#shown;
    while (shown.parts < this.#parts.length) {
      this.#build(recorder, shown, shared);
      recorder.submit();
    }
    const later = soon === undefined ? shown.grown : grownAt(soon);
    if (later !== shown.grown) this.#prepare(recorder, later, soon as number, shared);
    else this.#drop();

    if (view.eye[1] > HIGHEST) return;
    const towards = brightest(sun, moon);
    const close = dot(towards, shown.towards);
    // Light that is quite another cannot fade in.
    const anew = close === 0 || (cut && close < Math.cos(0.06));
    if (anew || (shown.slices === this.#depth && close < Math.cos(0.004))) {
      shown.towards = towards;
      shown.slices = 0;
    }
    const cycle = CYCLES[view.eye[1] < 3e4 ? 0 : 1];
    this.#light(recorder, shown, anew ? this.#depth : Math.ceil(this.#depth / cycle), shared);
  }

  /** A little of the clouds to come: first what they are like, then their light. */
  #prepare(recorder: Recorder, grown: number, days: number, shared: Resources) {
    if (!this.#next) {
      this.#next = this.#volumes(grown);
      const { sun, moon } = sunAndMoon(days, [0, EARTH_RADIUS, 0]);
      this.#next.towards = brightest(sun, moon);
    }
    if (this.#next.parts < this.#parts.length) this.#build(recorder, this.#next, shared);
    else this.#light(recorder, this.#next, AHEAD, shared);
  }

  /** Shows the clouds that were made ahead, and completes them if the cut came early. */
  #swap() {
    const before = this.#shown;
    this.#shown = this.#next as Volumes;
    this.#next = before;
    this.resources = this.#shown.resources;
    if (this.#shown.slices < this.#depth) this.#shown.towards = [0, 0, 0];
    this.#drop();
  }

  #drop() {
    if (!this.#next) return;
    this.#next.field.destroy();
    this.#next.light.destroy();
    this.#next.clear.destroy();
    this.#next = undefined;
    forgetGroups();
  }

  /** Models the next part of the clouds. */
  #build(recorder: Recorder, volumes: Volumes, shared: Resources) {
    const i = volumes.parts++;
    const tile = this.#size / TILES;
    const slab = this.#parts[i] as GPUBufferBinding;
    const origin = [(i % TILES) * tile, (Math.floor(i / TILES) % TILES) * tile, 0];
    const level = Math.floor(i / TILES ** 2);
    this.#slab.set({ origin, level, light: [0, 1, 0], grown: volumes.grown }, slab);
    const pass = recorder.compute('clouds');
    const fieldOut = volumes.resources.cumulusField as GPUTextureView;
    this.#model.dispatch(pass, { ...shared, slab, fieldOut }, tile / 8, tile / 8);
    if (volumes.parts === this.#parts.length) {
      this.#clearance.find(pass, { ...shared, cumulusField: fieldOut }, volumes.clear);
    }
    pass.end();
  }

  /** Lights some more slices. */
  #light(recorder: Recorder, volumes: Volumes, most: number, shared: Resources) {
    const count = Math.min(most, this.#depth - volumes.slices);
    if (count <= 0) return;
    const pass = recorder.compute('cloud light');
    const { cumulusField, cumulusLight } = volumes.resources as Record<string, GPUTextureView>;
    const io = { ...shared, cumulusField, lightOut: cumulusLight } as Resources;
    for (const end = volumes.slices + count; volumes.slices < end; volumes.slices++) {
      const slice = volumes.slices;
      const slab = this.#slabs[slice] as GPUBufferBinding;
      let [level, first] = [0, 0];
      while (slice * 2 >= first + (this.#slices[level] as number)) {
        first += this.#slices[level++] as number;
      }
      this.#slab.set({ origin: [0, 0, slice], level, light: volumes.towards }, slab);
      this.#shade.dispatch(pass, { ...io, slab }, this.#size / 16, this.#size / 16);
    }
    pass.end();
  }
}

const grownAt = (days: number) => Number(days > CALM_UNTIL);

/** Where most light comes from: east, up and north. */
function brightest(sun: Vec3, moon: Vec3): Vec3 {
  const key = sun[1] > -0.24 || moon[1] < 0 ? sun : moon;
  return normalize([key[0], Math.max(key[1], LOWEST), -key[2]]);
}
