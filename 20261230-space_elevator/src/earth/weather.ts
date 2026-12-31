import { Uniform } from '../gpu/layout.ts';
import { createMemory } from '../gpu/memory.ts';
import { ComputeKernel, type Resources } from '../gpu/pass.ts';
import type { Recorder } from '../gpu/recorder.ts';

import { clamp } from '../math.ts';
import type { World } from '../world.ts';
import { Clearance } from './clearance.ts';
import { view } from './ground.ts';
import { PLANET_FROM, WEATHER_LAYERS, WEATHER_TILES } from './layers.ts';

const MIPS = 8;
/** Texels across a cell of the grid that tells how far the air is clear, as in weather_bake.wgsl. */
const CLEAR_TEXELS = 4;
/** Days after which the clouds are drawn anew. */
const REFRESH = 0.05;
/** Seconds that a change takes to show. */
const DISSOLVE = 0.9;
/** Seconds between images from which on two tiles are drawn with each, as the film knows a cut only 3 s ahead. */
const SLOW = 0.025;
/** Layers that change. The one after them has single clouds, which stay as they are. */
const CHANGING = WEATHER_LAYERS.length - 1;
/** Metres. Only from higher up is the picture of planet_bake.wgsl needed, which begins to show a little further out. */
const FAR = PLANET_FROM - 40e3;

/** `slice` is where in the texture the layer lies. */
type Tile = { x: number; y: number; layer: number; slice: number; binding: GPUBufferBinding };

/** Maps of the clouds, see weather_bake.wgsl. There are two sets, as one turns into the other when time runs fast. */
export class Weather {
  readonly resources: Resources;
  readonly #device: GPUDevice;
  readonly #size: number;
  readonly #maps: GPUTexture[];
  readonly #near: GPUTexture;
  /** The same before it is known how far the air is clear. */
  readonly #clouds: GPUTexture;
  readonly #clearances: Clearance[];
  readonly #clear: ComputeKernel;
  readonly #views: GPUTextureView[];
  readonly #change: GPUBufferBinding;
  readonly #kernel: ComputeKernel;
  readonly #halve: ComputeKernel;
  readonly #tile: Uniform;
  readonly #tiles: Tile[];
  readonly #picture: Tile[];
  /** Which map shows, and the days that both are for. */
  #shown = 0;
  readonly #days = [Number.NaN, Number.NaN];
  /** Whether they have the picture as well. */
  readonly #pictured = [false, false];
  /** Steps towards the next one that are done, whether it is for the scene to come, and how much of it shows. */
  #done = 0;
  #ahead = false;
  #share = 0;

  constructor(device: GPUDevice, source: string, size: number) {
    this.#device = device;
    this.#size = size;
    const map = (layers: number) =>
      device.createTexture({
        size: [size, size, layers],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
        mipLevelCount: MIPS,
      });
    this.#maps = [map(CHANGING + 1), map(CHANGING + 1)];
    this.#near = map(1);
    this.#clouds = map(1);
    const cells = size / CLEAR_TEXELS;
    this.#clearances = ['markClouds', 'markTowers'].map(
      (mark) => new Clearance(device, source, mark, [cells, cells, 1]),
    );
    this.#clear = new ComputeKernel(device, source, 'weatherClear');
    this.#views = this.#maps.map((map) => map.createView({ dimension: '2d-array' }));
    this.#change = createMemory(device, 16, GPUBufferUsage.UNIFORM);
    this.resources = { weatherChange: this.#change, weatherNear: this.#near.createView() };
    this.#show();
    this.#kernel = new ComputeKernel(device, source, 'weatherMain');
    this.#halve = new ComputeKernel(device, source, 'halveMain');
    this.#tile = new Uniform(device, source, 'Weather');
    this.#tiles = Array.from({ length: CHANGING }, (_, layer) => this.#tilesOf(layer)).flat();
    this.#picture = this.#tilesOf(CHANGING + 1, CHANGING);
  }

  #tilesOf(layer: number, slice = layer): Tile[] {
    return Array.from({ length: WEATHER_TILES ** 2 }, (_, i) => ({
      binding: this.#tile.another(),
      x: ((i % WEATHER_TILES) * this.#size) / WEATHER_TILES,
      y: (Math.floor(i / WEATHER_TILES) * this.#size) / WEATHER_TILES,
      layer,
      slice,
    }));
  }

  /** Draws the layer that never changes. */
  bake(shared: Resources) {
    const tiles = this.#tilesOf(CHANGING);
    const work = (record: (pass: GPUComputePassEncoder) => void) => {
      const encoder = this.#device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      record(pass);
      pass.end();
      this.#device.queue.submit([encoder.finish()]);
    };
    for (const tile of tiles) {
      work((pass) => this.#draw(pass, view(this.#clouds, 0, 0), tile, 0, shared));
      tile.binding.buffer.destroy();
    }
    const grids = this.#clearances.map((clearance) => clearance.grid());
    work((pass) => {
      const clearMap = view(this.#clouds, 0, 0);
      for (const [i, clearance] of this.#clearances.entries()) {
        clearance.find(pass, { ...shared, clearMap }, grids[i] as GPUTexture);
      }
      const [clearFrom, clearHigh] = grids.map((grid) => grid.createView());
      const io = {
        clearMap,
        clearFrom,
        clearHigh,
        weatherOut: view(this.#near, 0, 0),
      } as Resources;
      this.#clear.dispatch(pass, io, this.#size / 8, this.#size / 8);
      this.#finish(pass, this.#near, shared);
    });
    for (const done of [...grids, this.#clouds, ...this.#clearances]) done.destroy();
  }

  /**
   * Keeps up with the days, a tile with each image. The clouds of the next scene are drawn ahead where the film knows it;
   * after any other cut, all is drawn at once.
   */
  update(recorder: Recorder, { days, dt, cut, soon, view }: World, shared: Resources) {
    const far = view.eye[1] > FAR;
    const next = 1 - this.#shown;
    const differs = (a: number, index: number) =>
      !(Math.abs(a - (this.#days[index] as number)) < REFRESH) || (far && !this.#pictured[index]);
    const complete = this.#done > this.#tilesFor(next).length;
    if (cut) {
      if (differs(days, this.#shown)) {
        if (complete && !differs(days, next)) this.#swap();
        else {
          this.#days[this.#shown] = days;
          this.#pictured[this.#shown] = far;
          for (let i = 0; i <= this.#tilesFor(this.#shown).length; i++) {
            this.#step(recorder, this.#shown, i, shared);
            recorder.submit();
          }
        }
      }
      this.#share = 0;
      this.#done = 0;
    } else if (this.#share > 0) {
      this.#share = clamp(this.#share + dt / DISSOLVE);
      if (this.#share === 1) {
        this.#swap();
        this.#share = 0;
      }
    } else {
      // Begun for another time than what is wanted now.
      if ((soon !== undefined) !== this.#ahead || (soon && differs(soon, next))) this.#done = 0;
      const wanted = soon ?? days;
      if (this.#done > 0 || differs(wanted, this.#shown)) {
        if (this.#done === 0) {
          this.#ahead = soon !== undefined;
          // All tiles are for the same time.
          this.#days[next] = wanted;
          this.#pictured[next] = far;
        }
        const count = this.#tilesFor(next).length;
        if (this.#done <= count) {
          for (let n = far || dt > SLOW ? 2 : 1; n > 0 && this.#done <= count; n--) {
            this.#step(recorder, next, this.#done++, shared);
          }
        } else if (!this.#ahead) {
          this.#done = 0;
          this.#share = 1e-3;
        }
      }
    }
    this.#device.queue.writeBuffer(
      this.#change.buffer,
      0,
      new Float32Array([this.#share, 0, 0, 0]),
    );
  }

  #tilesFor(index: number) {
    return this.#pictured[index] ? [...this.#tiles, ...this.#picture] : this.#tiles;
  }

  /** Draws one of the tiles of a map or, after the last one, its smaller images. */
  #step(recorder: Recorder, index: number, i: number, shared: Resources) {
    const pass = recorder.compute('weather');
    const map = this.#maps[index] as GPUTexture;
    const tile = this.#tilesFor(index)[i];
    if (tile) this.#draw(pass, view(map, tile.slice, 0), tile, this.#days[index] as number, shared);
    else this.#finish(pass, map, shared);
    pass.end();
  }

  #swap() {
    this.#shown = 1 - this.#shown;
    this.#show();
  }

  #show() {
    this.resources.weatherMap = this.#views[this.#shown] as GPUTextureView;
    this.resources.weatherNext = this.#views[1 - this.#shown] as GPUTextureView;
  }

  #draw(
    pass: GPUComputePassEncoder,
    weatherOut: GPUTextureView,
    tile: Tile,
    days: number,
    shared: Resources,
  ) {
    const { binding, x, y, layer } = tile;
    this.#tile.set({ origin: [x, y], layer, days, size: this.#size }, binding);
    const groups = this.#size / WEATHER_TILES / 8;
    this.#kernel.dispatch(pass, { ...shared, weather: binding, weatherOut }, groups, groups);
  }

  /** The smaller images. */
  #finish(pass: GPUComputePassEncoder, map: GPUTexture, shared: Resources) {
    for (let layer = 0; layer < map.depthOrArrayLayers; layer++) {
      for (let i = 1; i < MIPS; i++) {
        const groups = Math.ceil((this.#size >> i) / 8);
        const io = { mipFrom: view(map, layer, i - 1), mipOut: view(map, layer, i) };
        this.#halve.dispatch(pass, { ...shared, ...io }, groups, groups);
      }
    }
  }
}
