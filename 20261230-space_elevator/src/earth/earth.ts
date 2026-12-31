import geographyUrl from '../../assets/earth/geography.bin?url';
import { createStorageTexture } from '../gpu/memory.ts';
import { ComputeKernel, type Resources } from '../gpu/pass.ts';
import type { Recorder } from '../gpu/recorder.ts';
import { bake, startingAt } from '../gpu/work.ts';
import type { World } from '../world.ts';
import { Cumulus } from './cumulus.ts';
import { unpack } from './geography.ts';
import { Ground } from './ground.ts';
import { SIZES, SMALL_SIZES } from './layers.ts';
import { Meteors } from './meteors.ts';
import {
  airTableShader,
  backdropShader,
  cumulusShader,
  groundShader,
  noiseShader,
  waveShader,
  weatherShader,
} from './shaders.ts';
import { Villages } from './villages.ts';
import { Waves } from './waves.ts';
import { Weather } from './weather.ts';

/** Sizes of the tables, as in air.wgsl. */
const TABLES = { airDepthLut: [256, 96], airGlowLut: [96, 32], skyLightLut: [96, 16] } as const;
/** How often light is scattered at most, apart from the last time. */
const SCATTERINGS = 7;
const NOISE_SIZE = 128;
const NOISE_MIPS = 7;
const NOISE_PART = 32;

/** The planet: air, clouds, land and sea, as tables and maps that backdrop.wgsl draws from. */
export class Earth {
  readonly resources: Resources;
  readonly #device: GPUDevice;
  readonly #ground: Ground;
  readonly #weather: Weather;
  readonly #waves: Waves;
  readonly #cumulus: Cumulus;
  readonly #meteors: Meteors;
  readonly #villages: Villages;
  readonly #tables;
  readonly #kernels;
  readonly #noise: GPUTexture[];
  readonly #samplers: Resources;

  /** With `small`, it makes do with about a quarter of the memory, for phones. */
  constructor(device: GPUDevice, { small = false } = {}) {
    const sizes = small ? SMALL_SIZES : SIZES;
    this.#device = device;
    this.#ground = new Ground(device, groundShader, sizes.ground);
    this.#weather = new Weather(device, weatherShader, sizes.weather);
    this.#cumulus = new Cumulus(device, cumulusShader, sizes.cumulus);
    this.#waves = new Waves(device, waveShader);
    this.#meteors = new Meteors(device, backdropShader);
    this.#villages = new Villages(device, backdropShader);
    const table = (size: readonly number[]) => createStorageTexture(device, size).createView();
    this.#tables = {
      airDepthLut: table(TABLES.airDepthLut),
      airGlowLut: table(TABLES.airGlowLut),
      skyLightLut: table(TABLES.skyLightLut),
    };
    this.#noise = ['shapeNoise', 'detailNoise'].map((label) =>
      device.createTexture({
        label,
        size: [NOISE_SIZE, NOISE_SIZE, NOISE_SIZE],
        dimension: '3d',
        format: 'rgba8unorm',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
        mipLevelCount: NOISE_MIPS,
      }),
    );
    this.#kernels = {
      airDepth: new ComputeKernel(device, airTableShader, 'airDepthTable'),
      airGlow: new ComputeKernel(device, airTableShader, 'airGlowTable'),
      skyLight: new ComputeKernel(device, airTableShader, 'skyLightTable'),
      noise: new ComputeKernel(device, noiseShader, 'bakeTiles'),
      halve: new ComputeKernel(device, noiseShader, 'downsampleTile'),
    };
    const sampler = (options: GPUSamplerDescriptor) =>
      device.createSampler({
        magFilter: 'linear',
        minFilter: 'linear',
        mipmapFilter: 'linear',
        ...options,
      });
    const repeat = {
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      addressModeW: 'repeat',
    } as const;
    this.#samplers = { linearClamp: sampler({}), linearRepeat: sampler(repeat) };
    const [shape, detail] = this.#noise.map((texture) => texture.createView());
    this.resources = {
      ...this.#tables,
      ...this.#ground.resources,
      ...this.#weather.resources,
      ...this.#waves.resources,
      ...this.#cumulus.resources,
      ...this.#meteors.resources,
      ...this.#villages.resources,
      shapeNoise: shape as GPUTextureView,
      detailNoise: detail as GPUTextureView,
      mapSampler: sampler({ maxAnisotropy: 4 }),
    };
  }

  /** Computes all that stays the same, in small submissions. */
  async bake() {
    const packed = fetch(geographyUrl).then((response) => {
      if (!response.ok) throw new Error(`${geographyUrl}: ${response.status}`);
      return response.arrayBuffer();
    });
    this.#bakeNoise();
    this.#bakeAir();
    this.#weather.bake(this.#samplers);
    await this.#ground.bake(unpack(new Uint8Array(await packed)), this.#samplers);
  }

  #bakeAir() {
    const { airDepthLut, airGlowLut, skyLightLut } = this.#tables;
    const { airDepth, airGlow, skyLight } = this.#kernels;
    const groups = ([x, y]: readonly [number, number]) =>
      [Math.ceil(x / 8), Math.ceil(y / 8)] as const;
    const known: Resources = { ...this.#samplers, airDepthLut };
    // An odd number of rounds ends in the table that is kept. The one before the first holds the logarithm of no light.
    const { STORAGE_BINDING, TEXTURE_BINDING, COPY_DST } = GPUTextureUsage;
    const other = createStorageTexture(this.#device, TABLES.airGlowLut, {
      usage: STORAGE_BINDING | TEXTURE_BINDING | COPY_DST,
    });
    const [x, y] = TABLES.airGlowLut;
    const dark = new Uint16Array(x * y * 4).fill(0xce00);
    this.#device.queue.writeTexture({ texture: other }, dark, { bytesPerRow: x * 8 }, [x, y]);
    const spare = other.createView();
    const rounds = Array.from({ length: SCATTERINGS }, (_, i) => {
      const [from, to] = i % 2 ? [airGlowLut, spare] : [spare, airGlowLut];
      return (pass: GPUComputePassEncoder) =>
        airGlow.dispatch(
          pass,
          { ...known, airGlowLut: from, tableOut: to },
          ...groups(TABLES.airGlowLut),
        );
    });
    bake(this.#device, 'air', [
      (pass) => airDepth.dispatch(pass, { tableOut: airDepthLut }, ...groups(TABLES.airDepthLut)),
      ...rounds,
      (pass) =>
        skyLight.dispatch(
          pass,
          { ...known, airGlowLut, tableOut: skyLightLut },
          ...groups(TABLES.skyLightLut),
        ),
    ]);
    other.destroy();
  }

  #bakeNoise() {
    const level = (texture: GPUTexture, baseMipLevel: number) =>
      texture.createView({ baseMipLevel, mipLevelCount: 1 });
    const [shape, detail] = this.#noise as [GPUTexture, GPUTexture];
    const whole = { shapeOut: level(shape, 0), detailOut: level(detail, 0) };
    const parts = Array.from({ length: NOISE_SIZE / NOISE_PART }, (_, i) => {
      const from = startingAt(this.#device, 0, 0, i * NOISE_PART);
      return (pass: GPUComputePassEncoder) =>
        this.#kernels.noise.dispatch(
          pass,
          { ...whole, ...from },
          NOISE_SIZE / 8,
          NOISE_SIZE / 8,
          NOISE_PART,
        );
    });
    bake(this.#device, 'noise', [
      ...parts,
      (pass) => {
        for (const texture of this.#noise) {
          for (let i = 1; i < NOISE_MIPS; i++) {
            const size = NOISE_SIZE >> i;
            const io = { tileFrom: level(texture, i - 1), detailOut: level(texture, i) };
            const groups = Math.ceil(size / 8);
            this.#kernels.halve.dispatch(pass, { ...this.#samplers, ...io }, groups, groups, size);
          }
        }
      },
    ]);
  }

  /** Before each image. `shared` has what all shaders can use, such as the uniform of the main view. */
  prepare(recorder: Recorder, world: World, shared: Resources) {
    this.#weather.update(recorder, world, this.#samplers);
    this.#cumulus.update(recorder, world, {
      ...this.#samplers,
      shapeNoise: this.resources.shapeNoise as GPUTextureView,
    });
    // Maps and volumes may have changed places.
    for (const all of [this.resources, shared]) {
      Object.assign(all, this.#weather.resources, this.#cumulus.resources);
    }
    this.#waves.update(recorder, world.view.eye, shared);
    this.#meteors.update(world);
    this.#villages.update(world);
  }
}
