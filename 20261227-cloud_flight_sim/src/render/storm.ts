import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { clamp, lerp, smoothstep } from '../math.ts';
import { SOUND } from '../sim/flight.ts';
import { hash22 } from './hash.ts';

/** Segments in the main channel, and with all branches. */
export const MAIN_SEGMENTS = 64;
export const BOLT_SEGMENTS = MAIN_SEGMENTS + 4 * 16;

/** Most rain shafts drawn at once, the nearest first, without and with those of the great storm. */
export const ORDINARY_SHAFTS = 12;
export const MAX_SHAFTS = 32;

/** Spacing of the grid that large clouds are placed on, and the height their bases are measured from. */
const SPACING = 6400;
const CLOUD_FLOOR = 500;
const CLOUD_HEIGHT = 4096;
/** Cells to look in on either side of the camera. */
const REACH = 4;

/** Flashes further apart than this never add up to more than three in any one second. */
const MIN_INTERVAL = 2.5;
/** Share of strikes with a channel visible below the cloud. */
const GROUND_STRIKES = 0.3;

/** How far away thunder can be heard, in metres. */
const EARSHOT = 15000;

/** A large cloud. Horizontal positions are in cloud space, heights in metres above the sea. */
export type StormCell = {
  x: number;
  z: number;
  base: number;
  radius: number;
  tower: number;
  /** How heavily it rains, in [0, 1]. */
  rain: number;
};

function valueNoise(x: number, y: number, seed: number) {
  const [i, j] = [Math.floor(x), Math.floor(y)];
  const [u, v] = [smoothstep(0, 1, x - i), smoothstep(0, 1, y - j)];
  const at = (di: number, dj: number) => hash22(i + di, j + dj, seed)[0];
  return lerp(lerp(at(0, 0), at(1, 0), u), lerp(at(0, 1), at(1, 1), u), v);
}

/** The large clouds around a point, placed as cloud_generate.wgsl does. */
export function stormCells(
  x: number,
  z: number,
  coverage: number,
  storm: number,
  tempest?: readonly [x: number, z: number],
): StormCell[] {
  const cells: StormCell[] = [];
  const home = [Math.floor(x / SPACING), Math.floor(z / SPACING)] as const;
  for (let i = home[0] - REACH; i <= home[0] + REACH; i++) {
    for (let j = home[1] - REACH; j <= home[1] + REACH; j++) {
      const h = hash22(i, j, 11);
      const cx = (i + 0.5 + (h[0] - 0.5) * 0.7) * SPACING;
      const cz = (j + 0.5 + (h[1] - 0.5) * 0.7) * SPACING;
      const region =
        0.6 * valueNoise(cx / 23000, cz / 23000, 101) + 0.4 * valueNoise(cx / 9000, cz / 9000, 102);
      const roll =
        (0.9436 * cz - 0.3312 * cx) / 5200 + 1.2 * valueNoise(cx / 14000, cz / 14000, 105);
      const toTempest = tempest ? Math.hypot(cx - tempest[0], cz - tempest[1]) : Infinity;
      const drained =
        lerp(0.3, 1.2, smoothstep(3500, 6000, toTempest)) *
        (1 - smoothstep(55000, 110000, toTempest));
      const presence = clamp(
        (region - 0.5) * 1.8 + 0.24 * Math.cos(2 * Math.PI * roll) + coverage - drained,
      );
      const strength = smoothstep(0, 0.35, presence - 0.25 - 0.75 * h[2]);
      if (strength <= 0.02) continue;
      const g = hash22(i, j, 12);
      const radius = SPACING * lerp(0.12, 0.3, g[0] ** 2) * lerp(0.55, 1, strength);
      const base = 260 + 240 * valueNoise(cx / 17000, cz / 17000, 103);
      const tall = lerp(0.9, 2.5, g[1] * strength) + storm * 0.8;
      const wet = hash22(i, j, 16);
      cells.push({
        x: cx,
        z: cz,
        base: base + CLOUD_FLOOR,
        radius,
        tower: Math.min(radius * tall, CLOUD_HEIGHT - base - radius),
        rain: wet[0] < storm * 1.6 ? strength * lerp(0.4, 1, wet[1]) : 0,
      });
    }
  }
  return cells;
}

/** A stretch of a lightning channel, and its brightness relative to the main one. */
type Segment = { from: Vec3; to: Vec3; brightness: number };

/** Where lightning is, and the end of its channel when that can be seen. */
type Place = { at: Vec3; to?: Vec3 };

/** One of the few flashes in quick succession that make a strike. */
type Stroke = Place & { start: number; peak: number };
type Strike = { age: number; strokes: Stroke[]; bolt: Segment[] };

type Glow = Place & { brightness: number };

/** Sound on its way from the parts of a lightning channel, `travelled` metres from each. */
type Thunder = { sources: Vec3[]; travelled: number };

/** Brightness of a stroke `t` seconds after it began, at most 1. */
function brightness(peak: number, t: number) {
  // A soft onset over two or three frames rather than a hard cut.
  return t > 0 ? peak * Math.min(t / 0.04, 1) * Math.exp(-Math.max(t - 0.04, 0) / 0.075) : 0;
}

/** Lightning: when and where it strikes, and what is alight right now. */
export class Lightning {
  /** Distances in metres to the parts of lightning channels whose thunder arrives right now. */
  heard: number[] = [];
  #thunder: Thunder[] = [];
  #strike?: Strike;
  #wait = MIN_INTERVAL;
  readonly #random: () => number;

  constructor(random: () => number = Math.random) {
    this.#random = random;
  }

  /** Each stroke that is alight, in cloud space. */
  get glows(): Glow[] {
    const { age = 0, strokes = [] } = this.#strike ?? {};
    return strokes
      .map(({ at, to, start, peak }) => ({ at, to, brightness: brightness(peak, age - start) }))
      .filter((glow) => glow.brightness > 0.003);
  }

  /** All of them together, at the brightest. */
  get flash(): Glow | undefined {
    const { glows } = this;
    const sum = glows.reduce((total, glow) => total + glow.brightness, 0);
    if (sum < 0.01) return undefined;
    const { at } = glows.reduce((a, b) => (b.brightness > a.brightness ? b : a));
    return { at, brightness: sum };
  }

  /** The channel, relative to the brightness of `flash`. */
  get bolt(): Segment[] {
    const { flash, glows } = this;
    const lit = glows.reduce((sum, { to, brightness }) => sum + (to ? brightness : 0), 0);
    if (!flash || !lit) return [];
    const share = lit / flash.brightness;
    return (this.#strike?.bolt ?? []).map((s) => ({ ...s, brightness: s.brightness * share }));
  }

  clear() {
    this.#strike = undefined;
    this.heard = [];
    this.#thunder = [];
    this.#wait = MIN_INTERVAL;
  }

  /** Moves on by `dt` seconds. `camera` and `forward` are in cloud space. */
  update(
    cells: StormCell[],
    camera: Vec3,
    forward: Vec3,
    storm: number,
    dt: number,
    tempest?: readonly [x: number, z: number],
  ) {
    if (this.#strike) this.#strike.age += dt;
    this.#listen(camera, dt);
    this.#wait -= dt;
    if (this.#wait > 0) return;
    if (tempest) {
      this.#wait = MIN_INTERVAL - Math.log(1 - this.#random()) * 1.2;
      this.strikeWithin(tempest, camera);
      return;
    }
    this.#wait = MIN_INTERVAL - (Math.log(1 - this.#random()) * 2) / Math.max(storm, 0.05);
    const thunder = cells.filter((c) => c.rain > 0.25 && horizontal(c, camera) < 15000);
    // Favouring what is ahead, since most of the sky is out of view.
    const ahead = (c: StormCell) =>
      ((c.x - camera[0]) * forward[0] + (c.z - camera[2]) * forward[2]) / horizontal(c, camera);
    const [cell] = Array.from(
      { length: 3 },
      () => thunder[Math.floor(this.#random() * thunder.length)],
    )
      .filter((c) => c !== undefined)
      .sort((a, b) => ahead(b) - ahead(a));
    if (cell) this.strike(cell);
  }

  /** Sets off lightning in a cell. */
  strike(cell: StormCell, grounded = this.#random() < GROUND_STRIKES) {
    const around = (spread: number) => (this.#random() - 0.5) * 2 * spread * cell.radius;
    const height = grounded ? 0.15 : lerp(0.15, 0.75, this.#random());
    const at: Vec3 = [
      cell.x + around(0.35),
      cell.base + 150 + cell.tower * height,
      cell.z + around(0.35),
    ];
    const to: Vec3 | undefined = grounded
      ? [at[0] + around(0.2), 0, at[2] + around(0.2)]
      : undefined;
    const bolt = to ? this.#channel(at, to) : [];
    this.#begin(Array(2 + Math.round(this.#random())).fill({ at, to }), bolt);
    // Most of a channel lies hidden within the cloud, and its far end is heard seconds later.
    const heading = this.#random() * 2 * Math.PI;
    const reach = cell.radius * lerp(1.5, 3, this.#random());
    const end: Vec3 = [
      at[0] + Math.cos(heading) * reach,
      at[1] + around(0.2),
      at[2] + Math.sin(heading) * reach,
    ];
    const below = bolt.slice(0, MAIN_SEGMENTS).filter((_, i) => i % 8 === 7);
    const sources = [...this.#crooked(at, end, 3), ...below.map(({ to }) => to)];
    this.#thunder.push({ sources, travelled: 0 });
  }

  /** Sets off lightning in the great storm around `centre`, on the side of the camera. */
  strikeWithin([x, z]: readonly [number, number], camera: Vec3, kind = this.#random()) {
    const between = (a: number, b: number) => lerp(a, b, this.#random());
    const facing = Math.atan2(camera[2] - z, camera[0] - x);
    const around = (angle: number, radius: number, height: number): Vec3 => [
      x + Math.cos(angle) * radius,
      height,
      z + Math.sin(angle) * radius,
    ];
    // Nearby when one is right in it.
    const spread = Math.hypot(camera[0] - x, camera[2] - z) < 24000 ? 0.5 : 1.1;
    const angle = facing + between(-spread, spread);
    const inside = () => ({
      at: around(angle + between(-0.7, 0.7), between(12000, 23000), between(2500, 13000)),
    });
    const places: Place[] = [inside(), inside(), inside()];
    let bolt: Segment[] = [];
    if (kind < 0.65) {
      const [at, to] =
        kind < 0.35
          ? // Out of the wall and down to the sea.
            [
              around(angle, 25600, between(3800, 5600)),
              around(angle + between(-0.12, 0.12), between(24500, 29000), 0),
            ]
          : // Crawling out below the anvil.
            [
              around(angle, 26000, 8500),
              around(angle + between(-0.35, 0.35), between(36000, 42000), 10700),
            ];
      bolt = this.#channel(at, to);
      places[0] = places[2] = { at, to };
    }
    this.#begin(places, bolt);
    this.#thunder.push({
      sources: [...places.map(({ at }) => at), ...bolt.map(({ to }) => to)].filter(
        (_, i) => i % 8 === 0,
      ),
      travelled: 0,
    });
  }

  #begin(places: Place[], bolt: Segment[]) {
    let start = 0;
    const strokes = places.map((place, i) => {
      const stroke = { ...place, start, peak: i === 0 ? 0.8 : lerp(0.4, 1, this.#random()) };
      start += lerp(0.09, 0.2, this.#random());
      return stroke;
    });
    this.#strike = { age: 0, strokes, bolt };
  }

  /** Sound spreads out from where it began, so a fast aircraft can meet it early or outrun it. */
  #listen(camera: Vec3, dt: number) {
    this.heard = [];
    for (const thunder of this.#thunder) {
      thunder.travelled += SOUND * dt;
      thunder.sources = thunder.sources.filter((source) => {
        const distance = vec3.distance(source, camera);
        if (distance > thunder.travelled) return true;
        this.heard.push(distance);
        return false;
      });
    }
    this.#thunder = this.#thunder.filter(
      ({ sources, travelled }) => sources.length > 0 && travelled < EARSHOT,
    );
  }

  /** A channel with a few branches that die out on the way. */
  #channel(at: Vec3, end: Vec3): Segment[] {
    const wander = (amount: number) => (this.#random() - 0.5) * 2 * amount;
    const segments: Segment[] = [];
    const grow = (from: Vec3, to: Vec3, count: number, level: number) => {
      const path = this.#crooked(from, to, Math.log2(count));
      for (let i = 0; i < count; i++) {
        const [a, b] = [path[i], path[i + 1]] as [Vec3, Vec3];
        segments.push({ from: a, to: b, brightness: level });
      }
      return path;
    };
    const main = grow(at, end, MAIN_SEGMENTS, 1);
    const length = vec3.distance(at, end);
    for (const i of [16, 26, 34, 44]) {
      const from = main[i + Math.round(wander(4))] as Vec3;
      const reach = vec3.distance(from, end) * lerp(0.25, 0.6, this.#random());
      const on = (axis: number, sway: number) =>
        (from[axis] as number) +
        (((end[axis] as number) - (at[axis] as number)) / length + wander(sway)) * reach;
      const to: Vec3 = [on(0, 1), Math.min(on(1, 0.1), from[1]), on(2, 1)];
      grow(from, to, 16, lerp(0.03, 0.14, this.#random()));
    }
    return segments;
  }

  /** Repeatedly displaces midpoints of a line. */
  #crooked(from: Vec3, to: Vec3, levels: number): Vec3[] {
    let path = [from, to];
    for (let level = 0; level < levels; level++) {
      path = path.flatMap((a, i) => {
        const b = path[i + 1];
        if (!b) return [a];
        const kink = lerp(0.1, 0.26, level / levels) * vec3.distance(a, b);
        const middle = a.map((v, axis) => {
          const push = (this.#random() - 0.5) * 2 * kink * (axis === 1 ? 0.3 : 1);
          return (v + (b[axis] as number)) / 2 + push;
        }) as Vec3;
        return [a, middle];
      });
    }
    return path;
  }
}

const horizontal = (cell: StormCell, [x, , z]: Vec3) => Math.hypot(cell.x - x, cell.z - z);
