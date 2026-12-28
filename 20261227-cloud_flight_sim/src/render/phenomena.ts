import { uniformData } from '../gpu/layout.ts';
import { pipelinesReady, RasterPipeline, type Resources } from '../gpu/pass.ts';
import type { Profiler } from '../gpu/profiler.ts';
import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { ramp } from '../math.ts';
import { weatherShader } from '../shaders/index.ts';
import type { AircraftPose } from './aircraft.ts';
import {
  Lightning,
  MAIN_SEGMENTS,
  MAX_SHAFTS,
  ORDINARY_SHAFTS,
  type StormCell,
  stormCells,
} from './storm.ts';
import type { Tempest } from './tempest.ts';

/** Speed at which rain and hail fall, in m/s. */
const FALL = 9;
const HAIL_FALL = 25;
/** Distance in metres by which rain has faded out. */
const RAIN_RANGE = 24000;
/** The same for the great storm. */
const CURTAIN_RANGE = 90000;
const EARTH_RADIUS = 6360000;

type Rain = Pick<StormCell, 'x' | 'z' | 'base' | 'radius' | 'rain'>;
type Weather = { coverage: number; storm: number; aircraft: AircraftPose; velocity: Vec3 };

/** Rain, lightning and what else post.wgsl lays over the finished sky; see phenomena.wgsl. */
export class Phenomena {
  readonly views: Resources;
  readonly lightning = new Lightning();
  /** Camera-relative position and brightness of a flash, for `frame.flash`. */
  flash: [number, number, number, number] = [0, 0, 0, 0];
  /** The same of up to three places within the great storm, for `frame.glows`. */
  glows: (typeof this.flash)[] = [];
  /** The way from there to the end of a channel, for `frame.channels`. */
  channels: number[][] = [];
  /** How much of either falls around the camera, from 0 to 1. */
  rain = 0;
  hail = 0;
  #camera: Vec3 = [0, 0, 0];
  #forward: Vec3 = [0, 0, -1];
  readonly #device: GPUDevice;
  readonly #uniform;
  readonly #buffer: GPUBuffer;
  #tempest?: Tempest['centre'];
  #cells: StormCell[] = [];
  #key = '';
  /** The weather, and for how many seconds it has been the same. */
  #kind = '';
  #settled = 0;
  /** How far drops have come at the camera, in metres. */
  #fallen = 0;
  #draw?: RasterPipeline;
  /** Whether there is any rain or waterspout to draw. */
  #visible = false;

  constructor(device: GPUDevice) {
    this.#device = device;
    this.#uniform = uniformData(weatherShader, 'phenomena');
    this.#buffer = device.createBuffer({
      size: this.#uniform.buffer.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.views = { phenomena: { buffer: this.#buffer } };
  }

  /** For all but the first image. */
  async compile() {
    const draw = new RasterPipeline(this.#device, weatherShader, {
      fragment: 'drawWeather',
      targets: ['rgba16float', 'rgba16float'],
    });
    await pipelinesReady(this.#device);
    this.#draw = draw;
  }

  /** `camera` is in cloud space. */
  update(
    camera: Vec3,
    forward: Vec3,
    weather: Weather,
    dt: number,
    tempest: Tempest,
    flush: boolean,
  ) {
    const { coverage, storm, aircraft, velocity } = weather;
    const [x, y, z] = camera;
    this.#camera = camera;
    this.#forward = forward;
    const { centre, grown } = tempest;
    this.#tempest = grown;
    const key = [Math.floor(x / 3200), Math.floor(z / 3200), coverage, storm, centre].join();
    const kind = [coverage, storm, centre].join();
    if (kind !== this.#kind) this.#settled = 0;
    this.#kind = kind;
    this.#settled = flush ? Infinity : this.#settled + dt;
    // Clouds take a while to change with the weather, and rain waits for them.
    const falling = ramp(2, 5, this.#settled);
    if (key !== this.#key) {
      this.#key = key;
      this.#cells = storm > 0 ? stormCells(x, z, coverage, storm, centre) : [];
    }
    if (storm > 0) this.lightning.update(this.#cells, camera, forward, storm, dt, grown);
    else this.lightning.clear();
    const { flash, glows, bolt } = this.lightning;
    const local = (at: Readonly<Vec3>) => vec3.subtract(at, camera);
    this.flash = flash
      ? ([...local(flash.at), flash.brightness] as typeof this.flash)
      : [0, 0, 0, 0];

    this.glows = Array.from({ length: 3 }, (_, i) => {
      const glow = grown && glows[i];
      if (!glow) return [0, 0, 0, 0];
      // Next to one, eyes narrow before the whole picture turns white.
      const near = Math.min(Math.hypot(...local(glow.at)) / 6000, 1);
      return [...local(glow.at), glow.brightness * (0.25 + 0.75 * near)];
    }) as typeof this.glows;
    this.channels = this.glows.map((_, i) => {
      const { at, to } = glows[i] ?? {};
      return at && to ? [...vec3.subtract(to, at), 0] : [0, 0, 0, 0];
    });

    const inView = (cells: Rain[], range: number, share = 1) =>
      cells
        .map((cell) => {
          const offset = [cell.x - x, cell.z - z] as const;
          const distance = Math.hypot(...offset);
          const ahead = offset[0] * forward[0] + offset[1] * forward[2];
          const fade = ramp(range, range - 6000, distance);
          return { cell, offset, distance, ahead, density: cell.rain * fade * share };
        })
        .filter(({ density, ahead, cell }) => density > 0 && ahead > -cell.radius * 2)
        .sort((a, b) => a.distance - b.distance);
    const shafts = [
      ...inView(this.#cells, RAIN_RANGE, falling).slice(0, ORDINARY_SHAFTS),
      ...inView(tempest.curtains, CURTAIN_RANGE),
    ]
      .sort((a, b) => a.distance - b.distance)
      .slice(0, MAX_SHAFTS);
    const { spouts } = tempest;
    this.#visible = shafts.length + spouts.length > 0;
    const from = bolt.map((s) => local(s.from));
    const to = bolt.map((s) => local(s.to));
    const middle: Vec3 = bolt.length
      ? vec3.lerp(from[0] as Vec3, to[MAIN_SEGMENTS - 1] as Vec3, 0.5)
      : [0, 0, 0];
    const reach = Math.max(0, ...to.map((p) => vec3.distance(p, middle)));
    // The storm's own rain, or that of a shaft around the camera.
    const { rain: heavy, hail } = tempest.conditions([x, z], y);
    const around = shafts
      .filter(({ cell }) => y < cell.base)
      .map(
        ({ cell, distance, density }) => density * Math.max(1 - (distance / cell.radius) ** 2, 0),
      );
    const rain = Math.max(heavy, ...around);
    Object.assign(this, { rain, hail });
    const [vx = 0, vy = 0, vz = 0] = velocity;
    const fall = [-vx, -vy - (hail > 0.3 ? HAIL_FALL : FALL), -vz];
    this.#fallen = (this.#fallen + Math.hypot(...fall) * dt) % 50000;
    this.#uniform.set({
      fall,
      fallen: this.#fallen,
      rain,
      hail,
      shafts: shafts.map(({ cell, offset, distance, density }) => ({
        // The top is lifted into the cloud, and sinks behind the horizon with it.
        centre: [offset[0], cell.base + 120 - distance ** 2 / (2 * EARTH_RADIUS), offset[1]],
        radius: cell.radius * 0.85,
        density,
      })),
      shaftCount: shafts.length,
      ceiling: Math.max(0, ...shafts.map((s) => s.cell.base + 120)),
      // Slant included.
      clear: Math.min(1e9, ...shafts.map((s) => s.distance - s.cell.radius - 500)),
      bolt: bolt.map((s, i) => ({ start: from[i], brightness: s.brightness, end: to[i] })),
      boltCount: bolt.length,
      boltBound: [...middle, reach],
      right: aircraft.right,
      forward: aircraft.forward,
      offset: aircraft.offset,
      spouts: spouts.map((spout) => ({ ...spout, foot: [spout.foot[0] - x, spout.foot[1] - z] })),
      spoutCount: spouts.length,
      jet: aircraft.model === 'jet' ? 1 : 0,
    });
    this.#device.queue.writeBuffer(this.#buffer, 0, this.#uniform.buffer);
  }

  /** Rain and waterspouts, in front of the clouds and behind them. */
  draw(encoder: GPUCommandEncoder, to: GPUTextureView[], resources: Resources, profiler: Profiler) {
    const pass = encoder.beginRenderPass({
      colorAttachments: to.map((view) => ({
        view,
        loadOp: 'clear',
        clearValue: [0, 0, 0, 1],
        storeOp: 'store',
      })),
      ...profiler.mark('weather'),
    });
    if (this.#visible) this.#draw?.blit(pass, resources);
    pass.end();
  }

  /** Lightning on demand, in the nearest rainy cell ahead, for captures. */
  strike(grounded: boolean) {
    if (this.#tempest) {
      this.lightning.strikeWithin(this.#tempest, this.#camera, grounded ? 0.2 : 0.5);
      return;
    }
    const [x, , z] = this.#camera;
    const [fx = 0, , fz = 0] = this.#forward;
    const [cell] = this.#cells
      .map((c) => ({ c, distance: Math.hypot(c.x - x, c.z - z) }))
      .filter(({ c, distance }) => (c.x - x) * fx + (c.z - z) * fz > 0.8 * distance && c.rain > 0)
      .sort((a, b) => a.distance - b.distance);
    if (cell) this.lightning.strike(cell.c, grounded);
  }
}
