/** The ash plume of the nearest volcano: when there is one to see, and the pass that draws it. */

import { pipelinesReady, RasterPipeline, type Resources } from '../gpu/pass.ts';
import type { Profiler } from '../gpu/profiler.ts';
import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { clamp } from '../math.ts';
import { ashShader } from '../shaders/index.ts';
import { craterOf, type Island, nearestIsland } from './islands.ts';
import type { View } from './renderer.ts';

/** Spheres that hold the plume: metres downwind and above the lava lake, and radius. */
const BOUNDS = [
  [300, 1200, 1900],
  [1800, 3300, 2400],
  [5000, 3600, 2900],
  [9000, 3700, 4000],
  [13500, 3900, 5400],
] as const;
/** Distance to the crater over which the plume fades away in the haze. */
const FADE = [42000, 56000] as const;

/** As in volcano.wgsl: metres from the lava lake up to the level at which the ash floats away. */
const RISE = 3300;
/** Of the air above the lake, in m/s. */
const UPDRAUGHT = 22;

/**
 * The air in and around the plume, `downwind` and `aside` of the crater and `above` its lake in metres, along
 * the same axis as in ash.wgsl.
 */
export function airIn(downwind: number, aside: number, above: number, wind: number) {
  const bend = (500 + 75 * wind) ** 2;
  const u = Math.max(downwind + bend / RISE, 0);
  // The veil downwind rises slowly.
  const below = RISE + 0.04 * Math.max(downwind, 0) - above;
  const v = Math.max(below, 0);
  const r = Math.max(Math.hypot(u, v), 1);
  const outside = (below > 0 ? (u * v) / r : below) - bend / r;
  const along = Math.max((u * u - v * v) / r + RISE, 0);
  const height = 90 + 950 * (1 - Math.exp(-along / 3800));
  const away = Math.hypot(outside / height, aside / (90 + 0.21 * along));
  const within = 1 - clamp((away - 0.6) / 1.2);
  // It cools as it mixes with the air around, and only rises until the wind has bent it over.
  const heat = 1 / (1 + (along / 3600) ** 2);
  return {
    turbulence: within * (0.3 + 0.7 * heat),
    updraught: (UPDRAUGHT * within * heat * v) / r,
  };
}

export class AshPlume {
  readonly #device: GPUDevice;
  #march?: RasterPipeline;
  /** The nearest volcano. */
  volcano?: Island;
  /** How dense its plume is, from 0 to 1. */
  strength = 0;
  #wind: readonly [number, number] = [0, 0];

  constructor(device: GPUDevice) {
    this.#device = device;
  }

  /** For all but the first image. */
  async compile() {
    const march = new RasterPipeline(this.#device, ashShader, {
      fragment: 'marchAsh',
      targets: ['rgba16float', 'r32float'],
    });
    await pipelinesReady(this.#device);
    this.#march = march;
  }

  /** `calm` is 0 where the great storm leaves nothing of a plume. */
  update(camera: Vec3, wind: readonly [number, number], calm: number) {
    this.#wind = wind;
    const found = nearestIsland(camera, ({ kind }) => kind === 'volcano', FADE);
    this.volcano = found?.island;
    this.strength = this.#march && found ? found.presence * calm : 0;
  }

  /** What it does to the air at a world position. */
  conditions([x, y, z]: Vec3) {
    const { volcano, strength } = this;
    const crater = volcano && craterOf(volcano);
    if (!crater) return { turbulence: 0, updraught: 0 };
    const [wx, wz] = this.#wind;
    const speed = Math.hypot(wx, wz) || 1;
    const [dx, dz] = [x - volcano.x, z - volcano.z];
    const downwind = (dx * wx + dz * wz) / speed;
    const aside = (dz * wx - dx * wz) / speed;
    const { turbulence, updraught } = airIn(downwind, aside, y - crater.lake, speed);
    return { turbulence: strength * turbulence, updraught: strength * updraught };
  }

  /** Whether a `view` with an aspect ratio may show it. */
  shows({ position, forward, fov }: View, aspect: number) {
    const { volcano, strength } = this;
    const crater = volcano && craterOf(volcano);
    if (!crater || !strength) return false;
    const wind = this.#wind;
    const corner = Math.atan(Math.tan(fov / 2) * Math.hypot(1, aspect));
    const speed = Math.hypot(...wind) || 1;
    return BOUNDS.some(([downwind, up, radius]) => {
      const offset: Vec3 = [
        volcano.x + (wind[0] / speed) * downwind - position[0],
        crater.lake + up - position[1],
        volcano.z + (wind[1] / speed) * downwind - position[2],
      ];
      const distance = vec3.length(offset);
      if (distance < radius) return true;
      return vec3.angle(offset, forward) < corner + Math.asin(radius / distance);
    });
  }

  draw(encoder: GPUCommandEncoder, to: GPUTextureView[], resources: Resources, profiler: Profiler) {
    const pass = encoder.beginRenderPass({
      colorAttachments: to.map((view) => ({ view, loadOp: 'clear', storeOp: 'store' })),
      ...profiler.mark('ash'),
    });
    this.#march?.blit(pass, resources);
    pass.end();
  }
}
