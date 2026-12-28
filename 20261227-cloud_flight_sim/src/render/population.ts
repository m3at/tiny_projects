import { fromAttitude, type Quat } from '../linear/quat.ts';
import type { Vec3 } from '../linear/vec3.ts';
import { clamp, ramp, smoothstep } from '../math.ts';
import { ISLAND_SPACING, islandIn, islandsAround } from './islands.ts';
import { type Voyage, voyageAt } from './motion.ts';
import {
  type Color,
  type Lamp,
  type Prop,
  randomness,
  type Settlement,
  settle,
} from './settlement.ts';
import type { Heights } from './survey.ts';
import { dolphins, type Flock, rays, type Stage, Wildlife, whale } from './wildlife.ts';
import { MODELS, type Model } from './world-mesh.ts';

/** Metres within which islands are settled. */
const REACH = 24000;

/** Something to draw in this frame. */
export type Instance = {
  /** Relative to the camera in metres, but for y, which is above the sea or the ground. */
  at: Vec3;
  scale: number;
  turn: Quat;
  tint: Color;
  accent: Color;
  random: number;
  grounded: boolean;
  /** Mask of the samples of a pixel that it may fill, while one version of a mesh gives way to another. */
  samples: number;
  phase: number;
};

/** Metres from which a model can be seen. */
const SIGHT: Partial<Record<Model, number>> = {
  palm: 3500,
  tree: 3500,
  hut: 4500,
  house: 7000,
  longhouse: 7000,
  jetty: 7000,
  track: 2500,
  dinghy: 2500,
  church: 12000,
  lighthouse: 14000,
  freighter: 24000,
  tallship: 24000,
  gull: 1800,
  frigatebird: 2500,
  dolphin: 1500,
  shade: 1800,
};
/** Metres beyond which coarser versions of a mesh do, and the share of these at which they begin to show. */
export const DETAIL = [150, 560, 1200] as const;
export const FADE = 0.82;
/** The samples that belong to the coarser of two versions. */
const coarser = (distance: number, limit: number) => {
  const share = ramp(FADE, 1, distance / limit);
  return (1 << Math.round(4 * share)) - 1;
};

/** What a glow in glow.wgsl looks like. */
export const GlowKind = { Sprite: 0, Pool: 1, Streak: 2, Beam: 3, Puff: 4, Cast: 5 } as const;
export type Glow = {
  /** As for `Instance`. */
  at: Vec3;
  radius: number;
  /** Radiance, but for a puff the share of the light that it holds back. */
  color: Color;
  grounded: boolean;
  axis: Vec3;
  kind: number;
};
/** Metres from which light can be seen on the ground, and on the water. */
const POOL_SIGHT = 900;
const STREAK_SIGHT = 4000;
const PUFF_SIGHT = 6000;
const CAST_SIGHT = 7000;
/** Seconds that a lighthouse takes for a turn. */
const BEACON_PERIOD = 11;

/** Same as in world.wgsl, for the height of the sun and that below the great storm. */
const dusk = (sun: number, below: number, random: number) =>
  (1 - smoothstep(-0.05, 0.02, below + 0.07 * (random - 0.5))) * (1 + 5 * smoothstep(0, 0.25, sun));

const FREIGHT: Color[] = [
  [0.05, 0.09, 0.16],
  [0.3, 0.05, 0.03],
  [0.03, 0.12, 0.1],
];

/** Ships that cross the open sea, in cells without an island. */
function traffic(i: number, j: number): Voyage[] {
  if (islandIn(i, j)) return [];
  const random = randomness(i, j, 61);
  const kind = random.next();
  const model =
    kind < 0.12 ? 'tallship' : kind < 0.6 ? 'freighter' : kind < 0.8 ? 'sloop' : undefined;
  if (!model) return [];
  const centre: [number, number] = [(i + 0.5) * ISLAND_SPACING, (j + 0.5) * ISLAND_SPACING];
  return [
    {
      model,
      scale: 1,
      tint: model === 'tallship' ? [0.03, 0.03, 0.035] : random.pick(FREIGHT),
      accent: [0.72, 0.7, 0.66],
      random: random.next(),
      centre,
      size: [random.between(1500, 4500), random.between(1500, 4500)],
      bearing: random.between(0, 6.3),
      speed: model === 'freighter' ? 8 : 5,
    },
  ];
}

/** The light at the top of a boat's cabin or mast. */
function aboard({ model, x, z, scale, random }: Prop, bright: boolean): Lamp {
  const height = { trawler: 4.6, freighter: 21, tallship: 9 }[model as string] ?? 2.6;
  const color: Color = bright ? [48, 36, 22] : [30, 17, 7];
  const radius = height > 5 ? 0.35 : 0.13;
  return { x, z, y: height * scale, grounded: false, color, radius, random, ashore: true };
}

export type Camera = {
  position: Vec3;
  forward: Vec3;
  /** Tangent of the widest angle in view, to the corners of the image. */
  corner: number;
};

/** The aircraft, which wildlife shies away from: a world position, and a velocity in m/s. */
type Intruder = { position: Vec3; velocity: Vec3 };

export class Population {
  readonly instances = new Map<Model, Instance[][]>();
  /** Clearings around the camera: xz relative to it, radius, and the share of trees that stay. */
  clearings: [number, number, number, number][] = [];
  glows: Glow[] = [];
  /** Where the closest of what can be heard is, relative to the camera. */
  readonly heard: { gulls?: Vec3; ship?: Vec3 } = {};
  readonly #places = new Map<string, Settlement | undefined>();
  readonly #wildlife = new Wildlife();
  readonly #stage: Stage = {
    show: (prop, turn, phase) => this.#show(prop, turn, false, phase),
    puff: ([x, y, z], radius, cover) => {
      const at: Vec3 = [x - this.#camera[0], y, z - this.#camera[2]];
      if (Math.hypot(at[0], at[2]) > PUFF_SIGHT || cover < 0.01) return;
      const color: Color = [cover, 0, 0];
      this.glows.push({ at, radius, color, grounded: false, axis: [0, 0, 0], kind: GlowKind.Puff });
    },
  };
  #heights?: Heights;
  /** Strength of the lamps at a point relative to the camera, some of which are lit earlier than others. */
  #lit: (x: number, z: number, random: number) => number = () => 0;
  #time = 0;
  #wind = 0;
  #camera: Vec3 = [0, 0, 0];
  #forward: Vec3 = [0, 0, -1];
  #corner = 1;

  /** Islands stay empty until this is known. */
  set heights(heights: Heights) {
    this.#heights = heights;
  }

  /**
   * `sun` is the height of its direction, `wind` is where it blows to, as a compass direction, and `gloom`
   * how dark the great storm makes it at a point relative to the camera.
   */
  update(
    { position: camera, forward, corner }: Camera,
    aircraft: Intruder,
    sun: number,
    gloom: (x: number, z: number) => number,
    wind: number,
    time: number,
  ) {
    const seconds = clamp(time - this.#time, 0, 0.1);
    this.#camera = camera;
    this.#forward = forward;
    this.#corner = corner;
    this.#lit = (x, z, random) => dusk(sun, sun * (1 - 1.3 * gloom(x, z)), random);
    this.#wind = wind;
    this.#time = time;
    this.glows = [];
    this.instances.clear();
    this.clearings = [];
    this.heard.gulls = undefined;
    this.heard.ship = undefined;
    const flocks: [Flock, Vec3?][] = [];
    const [x, , z] = camera;
    const cells = Math.ceil(REACH / ISLAND_SPACING);
    const near = islandsAround(x, z, cells).filter(
      (island) => Math.hypot(island.x - x, island.z - z) < REACH + island.radius,
    );
    const keys = new Set(near.map(({ cell }) => cell.join()));
    for (const key of this.#places.keys()) if (!keys.has(key)) this.#places.delete(key);
    for (const island of near) {
      const key = island.cell.join();
      const place = this.#places.get(key);
      if (!place) {
        if (this.#heights && !this.#places.has(key)) {
          this.#places.set(key, undefined);
          void settle(island, this.#heights).then((found) => this.#places.set(key, found));
        }
        continue;
      }
      if (place.clearing) {
        const [cx, cz, radius] = place.clearing;
        this.clearings.push([cx - x, cz - z, radius, 0]);
      }
      for (const prop of place.props) this.#show(prop, prop.turn, true, 0);
      for (const lamp of place.lamps) this.#shine(lamp);
      for (const light of place.lights) this.#beacon(light);
      for (const boat of place.moored) this.#moor(boat);
      place.voyages.forEach((boat, i) => {
        this.#sail(boat);
        const { x: bx, z: bz, heading } = voyageAt(boat, time);
        const pace = Math.abs(boat.speed);
        const drift: Vec3 = [Math.sin(heading) * pace, 0, -Math.cos(heading) * pace];
        if (boat.model === 'trawler') {
          // Behind the boat, where the scraps are.
          const centre: Vec3 = [bx - drift[0] * 5, 9, bz - drift[2] * 5];
          flocks.push([{ id: `${key} ${i}`, kind: 'gulls', centre, count: 42, spread: 18 }, drift]);
        } else if (boat.random < 0.4) {
          this.#near([bx, 0, bz], 1500, () => dolphins(boat, this.#stage, time));
        }
      });
      for (const route of place.whales) {
        const { x: wx, z: wz } = voyageAt(route, time);
        this.#near([wx, 0, wz], 6000, () => whale(route, this.#stage, time));
      }
      for (const flock of place.flocks) flocks.push([flock]);
      for (const shoal of place.shoals) {
        this.#near([shoal.x, 0, shoal.z], 1500, () => rays(shoal, this.#stage, time));
      }
    }
    this.clearings.sort((a, b) => Math.hypot(a[0], a[1]) - Math.hypot(b[0], b[1]));
    const [i, j] = [Math.floor(x / ISLAND_SPACING), Math.floor(z / ISLAND_SPACING)];
    for (let a = i - 1; a <= i + 1; a++) {
      for (let b = j - 1; b <= j + 1; b++) for (const ship of traffic(a, b)) this.#sail(ship);
    }
    for (const [flock, drift] of flocks) {
      if (flock.kind === 'gulls') this.#hear('gulls', flock.centre);
      this.#near(flock.centre, 2500, () => {
        const { position, velocity } = aircraft;
        this.#wildlife.fly(flock, this.#stage, position, velocity, time, seconds, drift);
      });
    }
  }

  #near([x, y, z]: Vec3, reach: number, then: () => void) {
    const [cx, cy, cz] = this.#camera;
    if (Math.hypot(x - cx, y - cy, z - cz) < reach) then();
  }

  #hear(what: 'gulls' | 'ship', [x, y, z]: Vec3) {
    const [cx, cy, cz] = this.#camera;
    const at: Vec3 = [x - cx, y - cy, z - cz];
    if (Math.hypot(...at) < Math.hypot(...(this.heard[what] ?? [1e9]))) this.heard[what] = at;
  }

  #shine(lamp: Lamp) {
    const [camera, forward] = [this.#camera, this.#forward];
    const { y, radius, grounded } = lamp;
    const [x, z] = [lamp.x - camera[0], lamp.z - camera[2]];
    const lit = this.#lit(x, z, lamp.random);
    if (lit === 0) return;
    const distance = Math.hypot(x, z);
    const ahead = x * forward[0] + (y - camera[1]) * forward[1] + z * forward[2];
    if (ahead < -20) return;
    const glow = (kind: number, share = 1) => {
      const color = lamp.color.map((c) => c * lit * share) as Color;
      this.glows.push({ at: [x, y, z], radius, color, grounded, axis: [0, 0, 0], kind });
    };
    glow(GlowKind.Sprite);
    if (grounded && distance < POOL_SIGHT)
      glow(GlowKind.Pool, Math.min(1, 4 - (4 * distance) / POOL_SIGHT));
    if (lamp.ashore && distance < STREAK_SIGHT) {
      glow(GlowKind.Streak, Math.min(1, 4 - (4 * distance) / STREAK_SIGHT));
    }
  }

  /** The two beams of a lighthouse, and its flash when one of them points here. */
  #beacon([lx, lz]: [number, number]) {
    const [camera, time] = [this.#camera, this.#time];
    const [x, z] = [lx - camera[0], lz - camera[2]];
    const lit = this.#lit(x, z, 0.5);
    if (lit === 0) return;
    const distance = Math.hypot(x, z);
    // One lighthouse at a time lights up clouds, because that takes much of the screen.
    const casting = distance < CAST_SIGHT && this.glows.every(({ kind }) => kind !== GlowKind.Cast);
    for (const side of [0, Math.PI]) {
      const angle = (time / BEACON_PERIOD) * 2 * Math.PI + side + lx;
      const axis: Vec3 = [Math.sin(angle), 0.012, -Math.cos(angle)];
      const color = (share: number) => [900, 800, 620].map((c) => c * lit * share) as Color;
      const beam = { at: [x, 24, z] as Vec3, radius: 0.7, grounded: true, axis };
      this.glows.push({ ...beam, color: color(1), kind: GlowKind.Beam });
      if (casting) this.glows.push({ ...beam, color: color(1), kind: GlowKind.Cast });
      const aim = -(axis[0] * x + axis[2] * z) / Math.max(distance, 1);
      const flash = aim > 0 ? Math.exp(-(1 - aim) / 6e-4) : 0;
      this.glows.push({ ...beam, color: color(0.004 + 0.3 * flash), kind: GlowKind.Sprite });
      this.glows.push({ ...beam, color: color(0.004 + 0.1 * flash), kind: GlowKind.Streak });
    }
  }

  /** Boats at anchor point into the wind and swing about it. */
  #moor(boat: Prop) {
    const time = this.#time;
    const phase = boat.random * 40;
    const swing = 0.22 * Math.sin(time * 0.09 + phase) + 0.1 * Math.sin(time * 0.23 + phase * 3);
    const roll = 0.035 * Math.sin(time * 1.3 + phase);
    const turn = fromAttitude(
      this.#wind + Math.PI + swing,
      0.02 * Math.sin(time * 0.9 + phase),
      roll,
    );
    this.#show(boat, turn, false, phase);
    if (boat.model !== 'dinghy') this.#shine(aboard(boat, boat.random < 0.4));
  }

  #sail(boat: Voyage) {
    const time = this.#time;
    const { x, z, heading } = voyageAt(boat, time);
    const phase = boat.random * 40;
    // Sails fill on the side away from the wind, and lean the boat over.
    const across = Math.sin(this.#wind - heading);
    const large = boat.model === 'freighter' || boat.model === 'tallship';
    const heel = boat.model === 'sloop' ? 0.3 : boat.model === 'tallship' ? 0.09 : 0;
    const sea = large ? 0.012 : 0.045;
    const pitch = sea * Math.sin(time * (large ? 0.6 : 1.4) + phase);
    const roll = -heel * across + sea * Math.sin(time * (large ? 0.4 : 1.1) + phase * 2);
    const y = sea * 6 * Math.sin(time * (large ? 0.5 : 1.2) + phase * 3) - sea * 3;
    if (large) this.#hear('ship', [x, 15, z]);
    const placed = { ...boat, x, z, y };
    this.#show(placed, fromAttitude(heading, pitch, roll), false, across);
    this.#shine(aboard(placed, true));
    const length = large ? 90 : 14 * boat.scale;
    this.#show(
      { ...placed, model: 'wake', y: 0, scale: length },
      fromAttitude(heading),
      false,
      Math.abs(boat.speed),
    );
  }

  #show(prop: Prop, turn: Quat, grounded: boolean, phase: number) {
    const [camera, forward] = [this.#camera, this.#forward];
    const [x, y, z] = [prop.x - camera[0], prop.y, prop.z - camera[2]];
    // Called thousands of times a frame, for which Math.hypot is too slow.
    const distance = Math.sqrt(x * x + z * z);
    const sight = SIGHT[prop.model] ?? 5000;
    if (distance > sight) return;
    // Behind the camera, with room for shadows and for ships.
    const ahead = x * forward[0] + (y - camera[1]) * forward[1] + z * forward[2];
    const aside = Math.sqrt(Math.max(x * x + (y - camera[1]) ** 2 + z * z - ahead * ahead, 0));
    if (aside > Math.max(ahead + 120, 0) * this.#corner) return;
    const levels = this.instances.get(prop.model) ?? MODELS[prop.model].map(() => []);
    this.instances.set(prop.model, levels);
    const scale = prop.scale * Math.min(1, 8 * (1 - distance / sight));
    let samples = 15;
    for (const [detail, instances] of levels.entries()) {
      const limit = detail + 1 < levels.length ? DETAIL[detail as 0] : undefined;
      const further = limit ? samples & coarser(distance, limit * prop.scale) : 0;
      const own = samples & ~further;
      samples = further;
      if (own === 0) continue;
      const { tint, accent, random } = prop;
      instances.push({
        at: [x, y, z],
        scale,
        turn,
        tint,
        accent,
        random,
        grounded,
        samples: own,
        phase,
      });
    }
  }
}
