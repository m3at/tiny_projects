import { Uniform } from '../gpu/layout.ts';
import { createMemory } from '../gpu/memory.ts';
import { ComputeKernel, pipelinesReady, RasterPipeline, type Resources } from '../gpu/pass.ts';

import { climateImage } from './climate.ts';
import { drawCoasts, drawRegions } from './drawing.ts';
import type { Geography } from './geography.ts';
import { lampLists } from './lamps.ts';
import { LAYERS, RELIEF_LAYERS } from './layers.ts';

/** Tiles across a map, each of them a submission. */
const TILES = 2;
const { STORAGE_BINDING, TEXTURE_BINDING, COPY_DST, RENDER_ATTACHMENT } = GPUTextureUsage;
const levelsOf = (size: number) => Math.floor(Math.log2(size)) - 1;

type LampList = { memory: GPUBufferBinding; count: number };

/** The face of the Earth as maps, see ground_bake.wgsl. */
export class Ground {
  readonly resources: Resources;
  readonly #device: GPUDevice;
  readonly #maps: GPUTexture[];
  readonly #kernels;
  readonly #lamps;
  readonly #tile: Uniform;
  readonly #size: number;

  constructor(device: GPUDevice, source: string, size: number) {
    this.#size = size;
    this.#device = device;
    this.#maps = [LAYERS.length, RELIEF_LAYERS].map((layers) =>
      device.createTexture({
        size: [size, size, layers],
        format: 'rgba8unorm',
        usage: STORAGE_BINDING | TEXTURE_BINDING,
        mipLevelCount: levelsOf(size),
      }),
    );
    const [ground, relief] = this.#maps.map((map) => map.createView({ dimension: '2d-array' }));
    this.resources = { groundMap: ground as GPUTextureView, reliefMap: relief as GPUTextureView };
    const kernel = (name: string) => new ComputeKernel(device, source, name);
    this.#kernels = {
      elevation: kernel('elevationMain'),
      ground: kernel('groundMain'),
      halve: kernel('halveMain'),
      halveLight: kernel('halveLightMain'),
    };
    const add = { srcFactor: 'one', dstFactor: 'one' } as const;
    const target = { format: 'rgba16float' as const, blend: { color: add, alpha: add } };
    const primitive = { topology: 'triangle-strip' as const };
    const lamps = (vertex: string, fragment: string) =>
      new RasterPipeline(device, source, { vertex, fragment, targets: [target], primitive });
    this.#lamps = {
      towns: lamps('townVertex', 'townFragment'),
      roads: lamps('roadVertex', 'roadFragment'),
      halve: new RasterPipeline(device, source, {
        fragment: 'halveLamps',
        targets: ['rgba16float'],
      }),
    };
    this.#tile = new Uniform(device, source, 'Tile');
  }

  async bake(geography: Geography, shared: Resources) {
    const device = this.#device;
    const size = this.#size;
    const textures = this.#inputs(geography);
    const lamps = lampLists(geography);
    const lists = { towns: this.#lampList(lamps.towns), roads: this.#lampList(lamps.roads) };
    const all: Resources = {
      ...shared,
      coastMap: textures.coast.createView(),
      heightRegions: textures.heights.createView(),
      groundRegions: textures.ground.createView(),
      wetRegions: textures.wet.createView(),
      climateMap: textures.climate.createView(),
      elevationMap: textures.elevation.createView(),
      lampMap: textures.lamps.createView(),
    };
    await pipelinesReady(device);

    // Without waiting for any of it: Firefox tells that work is done ten times a second at most.
    const work = (name: string, record: (encoder: GPUCommandEncoder) => void) => {
      const encoder = device.createCommandEncoder({ label: name });
      record(encoder);
      device.queue.submit([encoder.finish()]);
    };
    const tiles: GPUBufferBinding[] = [];
    const tile = (x: number, y: number, layer: number) => {
      const binding = this.#tile.another();
      this.#tile.set({ origin: [x, y], layer, size }, binding);
      tiles.push(binding);
      return binding;
    };
    const [ground, relief] = this.#maps as [GPUTexture, GPUTexture];
    const step = size / TILES;
    for (const [layer, area] of LAYERS.entries()) {
      const coasts = drawCoasts(geography, area, size);
      const layout = { bytesPerRow: size * 4 };
      device.queue.writeTexture({ texture: textures.coast }, coasts, layout, [size, size]);
      work('coasts and lamps', (encoder) => {
        const own = { ...shared, tile: tile(0, 0, layer) };
        this.#halve(encoder, textures.coast, 0, this.#kernels.halve, own);
        this.#drawLamps(encoder, textures.lamps, lists, own);
      });
      const outputs = {
        elevationOut: textures.elevation.createView(),
        groundOut: view(ground, layer, 0),
        reliefOut: layer < RELIEF_LAYERS ? view(relief, layer, 0) : textures.relief.createView(),
      };
      for (const kernel of [this.#kernels.elevation, this.#kernels.ground]) {
        for (let i = 0; i < TILES ** 2; i++) {
          const own = tile((i % TILES) * step, Math.floor(i / TILES) * step, layer);
          work('ground', (encoder) => {
            const pass = encoder.beginComputePass();
            kernel.dispatch(pass, { ...all, ...outputs, tile: own }, step / 8, step / 8);
            pass.end();
          });
        }
      }
      work('smaller maps', (encoder) => {
        this.#maps.forEach((map, i) => {
          if (layer >= map.depthOrArrayLayers) return;
          const own = { ...shared, tile: tile(0, 0, i) };
          this.#halve(encoder, map, layer, this.#kernels.halveLight, own);
        });
      });
    }
    for (const { buffer } of [...tiles, lists.towns.memory, lists.roads.memory]) buffer.destroy();
    for (const texture of Object.values(textures)) texture.destroy();
  }

  /** Textures that are only needed while the maps are made. */
  #inputs(geography: Geography) {
    const size = this.#size;
    const texture = (
      format: GPUTextureFormat,
      usage: number,
      mipLevelCount = 1,
      extent = [size, size],
    ) =>
      this.#device.createTexture({
        size: extent,
        format,
        usage: usage | TEXTURE_BINDING,
        mipLevelCount,
      });
    const image = (
      texels: Uint8Array<ArrayBuffer> | Uint8ClampedArray<ArrayBuffer>,
      extent: [width: number, height: number] = [size, size],
    ) => {
      const target = texture('rgba8unorm', COPY_DST, 1, extent);
      const layout = { bytesPerRow: extent[0] * 4 };
      this.#device.queue.writeTexture({ texture: target }, texels, layout, extent);
      return target;
    };
    const regions = drawRegions(geography, LAYERS[0], size);
    const climate = climateImage();
    return {
      heights: image(regions.heights),
      ground: image(regions.ground),
      wet: image(regions.wet),
      climate: image(climate.texels, [climate.width, climate.height]),
      elevation: texture('r32float', STORAGE_BINDING),
      coast: texture('rgba8unorm', COPY_DST | STORAGE_BINDING, levelsOf(size)),
      lamps: texture('rgba16float', RENDER_ATTACHMENT, levelsOf(size)),
      // For layers whose relief is not kept.
      relief: texture('rgba8unorm', STORAGE_BINDING),
    };
  }

  #lampList(data: Float32Array<ArrayBuffer>): LampList {
    const memory = createMemory(this.#device, data.byteLength, GPUBufferUsage.STORAGE);
    this.#device.queue.writeBuffer(memory.buffer, 0, data);
    return { memory, count: data.length / 8 };
  }

  /** Lamps as light that adds up, and its mean over ever larger texels. */
  #drawLamps(
    encoder: GPUCommandEncoder,
    map: GPUTexture,
    { towns, roads }: { towns: LampList; roads: LampList },
    shared: Resources,
  ) {
    for (let i = 0; i < map.mipLevelCount; i++) {
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view: view(map, 0, i), loadOp: 'clear', storeOp: 'store' }],
      });
      if (i > 0) {
        this.#lamps.halve.blit(pass, { ...shared, lampMap: view(map, 0, i - 1) });
      } else {
        this.#lamps.roads.bind(pass, { ...shared, lampList: roads.memory });
        pass.draw(4, roads.count);
        this.#lamps.towns.bind(pass, { ...shared, lampList: towns.memory });
        pass.draw(4, towns.count);
      }
      pass.end();
    }
  }

  #halve(
    encoder: GPUCommandEncoder,
    map: GPUTexture,
    layer: number,
    kernel: ComputeKernel,
    shared: Resources,
  ) {
    const pass = encoder.beginComputePass();
    for (let i = 1; i < map.mipLevelCount; i++) {
      const groups = Math.ceil((map.width >> i) / 8);
      kernel.dispatch(
        pass,
        { ...shared, mipFrom: view(map, layer, i - 1), mipOut: view(map, layer, i) },
        groups,
        groups,
      );
    }
    pass.end();
  }
}

/** One level of one layer. */
export const view = (map: GPUTexture, baseArrayLayer: number, baseMipLevel: number) =>
  map.createView({
    dimension: '2d',
    baseArrayLayer,
    arrayLayerCount: 1,
    baseMipLevel,
    mipLevelCount: 1,
  });
