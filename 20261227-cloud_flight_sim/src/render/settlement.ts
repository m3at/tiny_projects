import { fromAttitude, type Quat } from '../linear/quat.ts';
import type { Vec3 } from '../linear/vec3.ts';
import { clamp } from '../math.ts';
import { hash22 } from './hash.ts';
import { archesOf, type Island } from './islands.ts';
import type { Voyage } from './motion.ts';
import type { Heights } from './survey.ts';
import type { Flock, Shoal } from './wildlife.ts';
import type { Model } from './world-mesh.ts';

export type Color = Vec3;

/** Something to see in the world. */
export type Prop = {
  model: Model;
  /** World position in metres. */
  x: number;
  z: number;
  /** Above the ground, or above the sea where that is higher. */
  y: number;
  scale: number;
  tint: Color;
  accent: Color;
  /** In [0, 1], and different for each. */
  random: number;
};

/** A light that is lit at night. */
export type Lamp = {
  x: number;
  y: number;
  z: number;
  /** Whether `y` is above the ground rather than the sea. */
  grounded: boolean;
  color: Color;
  /** In metres. */
  radius: number;
  /** In [0, 1], for when it is lit. */
  random: number;
  /** Whether it stands close enough to the water to shine on it. */
  ashore: boolean;
};

export type Settlement = {
  lamps: Lamp[];
  /** What stands on the ground, and which way it faces. */
  props: (Prop & { turn: Quat })[];
  moored: Prop[];
  voyages: Voyage[];
  whales: Voyage[];
  flocks: Flock[];
  shoals: Shoal[];
  /** World positions of lighthouses. */
  lights: [number, number][];
  /** Where trees make way for houses: world position and radius. */
  clearing?: Vec3;
};

const DIRECTIONS = 72;
const STEPS = 48;

const PLAIN: Color = [0.4, 0.35, 0.28];
const ROOFS: Color[] = [
  [0.27, 0.075, 0.05],
  [0.24, 0.11, 0.07],
  [0.24, 0.2, 0.17],
  [0.09, 0.14, 0.18],
  [0.1, 0.16, 0.125],
  [0.36, 0.34, 0.31],
];
const WALLS: Color[] = [
  [0.72, 0.68, 0.6],
  [0.66, 0.54, 0.36],
  [0.36, 0.56, 0.58],
  [0.7, 0.4, 0.32],
  [0.42, 0.33, 0.24],
  [0.74, 0.72, 0.68],
];
const LANTERN: Color = [40, 21, 7.5];
const HULLS: Color[] = [
  [0.7, 0.7, 0.68],
  [0.1, 0.26, 0.45],
  [0.05, 0.34, 0.33],
  [0.55, 0.09, 0.05],
  [0.65, 0.4, 0.06],
  [0.72, 0.72, 0.7],
];

/** An endless supply of numbers in [0, 1) that is the same for the same seeds. */
export function randomness(i: number, j: number, seed: number) {
  let index = 0;
  let numbers: number[] = [];
  const next = () => {
    if (numbers.length === 0) numbers = [...hash22(i * 4096 + index++, j, seed)];
    return numbers.pop() as number;
  };
  return {
    next,
    between: (a: number, b: number) => a + (b - a) * next(),
    pick: <T>(from: readonly T[]) => from[Math.floor(next() * from.length)] as T,
  };
}

/** Where the open sea begins, in DIRECTIONS equal steps of the compass, and points in shallow water. */
async function coastline({ x, z, radius }: Island, heights: Heights) {
  const reach = (step: number) => radius * (0.25 + (2 * step) / STEPS);
  const points = Array.from({ length: DIRECTIONS * STEPS }, (_, i): [number, number] => {
    const angle = (Math.floor(i / STEPS) / DIRECTIONS) * 2 * Math.PI;
    const r = reach(i % STEPS);
    return [x + Math.sin(angle) * r, z - Math.cos(angle) * r];
  });
  const found = await heights(points);
  const shallows = points.filter((_, i) => (found[i] ?? 0) < -2.5 && (found[i] ?? 0) > -7);
  const shore = Array.from({ length: DIRECTIONS }, (_, d) => {
    const at = (step: number) => found[d * STEPS + step] ?? -90;
    let step = STEPS - 2;
    while (step > 0 && at(step) < 0.5) step--;
    const crossing = (at(step) - 0.5) / Math.max(at(step) - at(step + 1), 1e-3);
    // The land some way behind the shore tells cliffs from beaches.
    return { radius: reach(step + clamp(crossing)), height: at(step - 2) };
  });
  return { shore, shallows };
}

const GRID = 20;
const COLUMNS = 57;
const ROWS = 47;
/** Metres of sea that the grid covers. */
const OFFSHORE = 380;

/** Lays out what people have built on an island, the same every time. */
export async function settle(island: Island, heights: Heights): Promise<Settlement> {
  const { cell, x, z, kind, harbour } = island;
  const random = randomness(...cell, 60);
  const result: Settlement = {
    props: [],
    moored: [],
    voyages: [],
    lights: [],
    lamps: [],
    whales: [],
    flocks: [],
    shoals: [],
  };
  const { shore: edge, shallows } = await coastline(island, heights);
  const coast = edge.map(({ radius }) => radius);
  const shore = (angle: number) => {
    const d = (((angle / (2 * Math.PI)) % 1) + 1) * DIRECTIONS;
    const i = Math.floor(d);
    const [a = 0, b = 0] = [coast[i % DIRECTIONS], coast[(i + 1) % DIRECTIONS]];
    return a + (b - a) * (d - i);
  };

  // A lighthouse on the headland that sticks out most.
  if (random.next() < 0.6) {
    const sharpness = coast.map((r, d) => {
      const beside = (o: number) => coast[(d + o + DIRECTIONS) % DIRECTIONS] ?? 0;
      return r - (beside(-4) + beside(4)) / 2;
    });
    const angle = (sharpness.indexOf(Math.max(...sharpness)) / DIRECTIONS) * 2 * Math.PI;
    const r = shore(angle) - 55;
    const at: [number, number] = [x + Math.sin(angle) * r, z - Math.cos(angle) * r];
    result.lights.push(at);
    result.props.push({
      model: 'lighthouse',
      x: at[0],
      z: at[1],
      y: 0,
      turn: fromAttitude(angle + Math.PI),
      scale: 1.15,
      tint: [0.45, 0.05, 0.03],
      accent: PLAIN,
      random: random.next(),
    });
  }

  // Boats keep well clear of the coast.
  const outside = Math.max(...coast) + 500;
  const boats = kind === 'volcano' ? 1 : 4;
  for (let i = 0; i < boats; i++) {
    const trawler = i % 4 === 3;
    const bearing = harbour + random.between(-0.9, 0.9);
    const size: [number, number] = [random.between(250, 500), random.between(400, 1100)];
    const out = outside + size[0] + random.between(0, trawler ? 1500 : 500);
    result.voyages.push({
      model: trawler ? 'trawler' : 'sloop',
      scale: random.between(0.9, 1.25),
      tint: random.pick(HULLS),
      accent: PLAIN,
      random: random.next(),
      centre: [x + Math.sin(bearing) * out, z - Math.cos(bearing) * out],
      size,
      bearing,
      speed: (random.next() < 0.5 ? -1 : 1) * random.between(3, trawler ? 4 : 5.5),
    });
  }

  // Seabirds nest where the coast is highest, and circle over the lagoons.
  const colony = edge.reduce(
    (best, { height }, d) => (height > (edge[best]?.height ?? 0) ? d : best),
    0,
  );
  const cliff = Math.max(edge[colony]?.height ?? 0, 0);
  const beside = (d: number, off: number): [number, number] => {
    const [angle, r] = [(d / DIRECTIONS) * 2 * Math.PI, (coast[d % DIRECTIONS] ?? 0) + off];
    return [x + Math.sin(angle) * r, z - Math.cos(angle) * r];
  };
  const flock = (
    d: number,
    off: number,
    y: number,
    count: number,
    spread: number,
    high = false,
  ) => {
    const [fx, fz] = beside(d % DIRECTIONS, off);
    const id = `${cell} at ${result.flocks.length}`;
    const kindOf = high ? 'frigates' : 'gulls';
    result.flocks.push({ id, kind: kindOf, centre: [fx, y, fz], count, spread });
  };
  flock(colony, 25, 18 + Math.min(0.45 * cliff, 110), 90, 45);
  flock(colony + 9, 0, 22, 45, 30);
  flock(Math.floor(random.next() * DIRECTIONS), -0.3 * island.radius, 300, 12, 80, true);
  // And in front of both mouths of an arch, in the wind that blows through it.
  for (const [i, arch] of archesOf(island).entries()) {
    for (const side of [-1, 1]) {
      const out = side * (i === 0 ? 115 : 195);
      const [fx, fz] = [
        arch.x + Math.sin(arch.heading) * out,
        arch.z - Math.cos(arch.heading) * out,
      ];
      const id = `${cell} arch ${i} ${side}`;
      result.flocks.push({ id, kind: 'gulls', centre: [fx, 48, fz], count: 30, spread: 32 });
    }
  }
  for (let i = 0; i < 4 && shallows.length > 0; i++) {
    const [sx, sz] = random.pick(shallows);
    result.shoals.push({ x: sx, z: sz, count: 3 + Math.floor(random.next() * 4) });
  }
  if (random.next() < 0.75) {
    const bearing = random.between(0, 2 * Math.PI);
    const out = outside + random.between(600, 1200);
    result.whales.push({
      model: 'whale',
      scale: random.between(0.85, 1.1),
      tint: [0.028, 0.032, 0.038],
      accent: [0.2, 0.21, 0.22],
      random: random.next(),
      centre: [x + Math.sin(bearing) * out, z - Math.cos(bearing) * out],
      size: [400, 700],
      bearing,
      speed: 2.4,
    });
  }
  // Yachts anchor between the towers of a lagoon, where they can swing without touching rock.
  const berths =
    kind === 'karst' && shallows.length > 0
      ? Array.from({ length: 14 }, () => random.pick(shallows))
      : [];
  const around = await heights(
    berths.flatMap(([bx, bz]) =>
      Array.from({ length: 8 }, (_, k): [number, number] => [
        bx + 22 * Math.sin((k * Math.PI) / 4),
        bz + 22 * Math.cos((k * Math.PI) / 4),
      ]),
    ),
  );
  const open = berths.filter((_, i) => around.slice(i * 8, i * 8 + 8).every((h) => h < -1.5));
  for (const [bx, bz] of open.slice(0, 7)) {
    result.moored.push({
      model: random.next() < 0.7 ? 'yacht' : 'dinghy',
      x: bx,
      y: 0,
      z: bz,
      scale: random.between(0.9, 1.2),
      tint: random.pick(HULLS),
      accent: PLAIN,
      random: random.next(),
    });
  }
  if (kind !== 'ridges' && kind !== 'volcano') return result;

  // A village at the harbour or where the shore next to it has room for one, or a hamlet on a volcano, where
  // the lava flows of volcano.wgsl leave the widest gap.
  const hamlet = kind === 'volcano';
  for (const aside of [0, 0.35, -0.35, 0.7, -0.7]) {
    const towards = harbour + aside + (hamlet ? 2.6 : 0);
    const half = hamlet ? 130 : 300;
    if (await village(towards, half, shore(towards), island, heights, random, result)) break;
  }
  return result;
}

/**
 * Adds a village to `result`, `half` as wide as it is in metres, unless there is no even shore for it at a
 * compass direction.
 */
async function village(
  towards: number,
  half: number,
  start: number,
  { x, z }: Island,
  heights: Heights,
  random: ReturnType<typeof randomness>,
  result: Settlement,
) {
  // The grid has `u` metres along the shore and `v` metres inland of it.
  const [sin, cos] = [Math.sin(towards), Math.cos(towards)];
  const world = (u: number, v: number): [number, number] => {
    const r = start - v;
    return [x + sin * r + cos * u, z - cos * r + sin * u];
  };
  const left = ((COLUMNS - 1) / 2) * GRID;
  const ground = await heights(
    Array.from({ length: COLUMNS * ROWS }, (_, i) =>
      world((i % COLUMNS) * GRID - left, Math.floor(i / COLUMNS) * GRID - OFFSHORE),
    ),
  );
  const height = (u: number, v: number) => {
    const c = clamp((u + left) / GRID, 0, COLUMNS - 1.001);
    const r = clamp((v + OFFSHORE) / GRID, 0, ROWS - 1.001);
    const at = (dc: number, dr: number) =>
      ground[(Math.floor(r) + dr) * COLUMNS + Math.floor(c) + dc] ?? -90;
    const [f, g] = [c % 1, r % 1];
    return (at(0, 0) * (1 - f) + at(1, 0) * f) * (1 - g) + (at(0, 1) * (1 - f) + at(1, 1) * f) * g;
  };
  const steepness = (u: number, v: number) =>
    Math.hypot(height(u + 10, v) - height(u - 10, v), height(u, v + 10) - height(u, v - 10)) / 20;
  /** Distance inland at which the ground first rises to a height. */
  const inlandAt = (u: number, level: number) => {
    for (let v = -OFFSHORE; v < 300; v += 4) if (height(u, v) > level) return v;
    return undefined;
  };

  const occupied: Vec3[] = [];
  const free = (u: number, v: number, r: number) =>
    occupied.every(([a, b, s]) => Math.hypot(u - a, v - b) > r + s);
  const make = (model: Model, u: number, v: number, options: Partial<Prop> = {}): Prop => {
    const [px, pz] = world(u, v);
    return {
      model,
      x: px,
      z: pz,
      y: 0,
      scale: 1,
      tint: random.pick(ROOFS),
      accent: random.pick(WALLS),
      random: random.next(),
      ...options,
    };
  };
  /** `facing` is a direction in the grid: 0 inland, clockwise. */
  const place = (
    model: Model,
    u: number,
    v: number,
    facing: number,
    { room = 0, ...options }: Partial<Prop> & { room?: number } = {},
  ) => {
    if (room > 0) occupied.push([u, v, room]);
    const turn = fromAttitude(towards + Math.PI - facing);
    result.props.push({ ...make(model, u, v, options), turn });
  };

  const light = (u: number, v: number, y: number, color = LANTERN) => {
    const [px, pz] = world(u, v);
    const ashore = height(u, v) < 6;
    const radius = random.between(0.1, 0.17);
    result.lamps.push({
      x: px,
      z: pz,
      y,
      grounded: true,
      color,
      radius,
      random: random.next(),
      ashore,
    });
  };

  const paths: [number, number][][] = [];
  const road: [number, number][] = [];
  for (let u = -left + 60; u <= left - 60; u += 12) {
    const v = inlandAt(u, 3.1);
    if (v !== undefined) road.push([u, v + 14]);
  }
  const buildable = ([u, v]: [number, number]) =>
    Math.abs(u) < half && height(u, v + 40) > 3.2 && steepness(u, v + 40) < 0.28;
  if (road.filter(buildable).length < half * 0.116) return false;
  // The shore is ragged, but people cut its corners.
  for (let pass = 0; pass < 6; pass++) {
    for (let i = 1; i + 1 < road.length; i++) {
      const [before, here, after] = [road[i - 1], road[i], road[i + 1]] as [number, number][];
      (here as [number, number])[1] = ((before?.[1] ?? 0) + (after?.[1] ?? 0)) / 2;
    }
  }
  paths.push(road);
  const middle = road.filter(([u]) => Math.abs(u) < 0.87 * half);
  for (const at of [-190, -60, 70, 200].filter((u) => Math.abs(u) < 0.7 * half)) {
    const from = middle.find(([u]) => u >= at);
    if (!from) continue;
    const lane: [number, number][] = [from];
    let direction = random.between(-0.35, 0.35);
    for (let i = 0; i < random.between(10, 24); i++) {
      const [u, v] = lane.at(-1) as [number, number];
      direction += random.between(-0.22, 0.22) - direction * 0.1;
      const next: [number, number] = [u + 12 * Math.sin(direction), v + 12 * Math.cos(direction)];
      if (height(...next) > 34 || steepness(...next) > 0.26) break;
      lane.push(next);
    }
    paths.push(lane);
  }

  // The church stands at the end of a lane, above the other houses.
  const lane = paths[2] ?? road;
  const [cu, cv] = lane[Math.min(7, lane.length - 1)] ?? [0, 60];
  if (half > 200 && steepness(cu + 22, cv) < 0.3) {
    place('church', cu + 22, cv, random.between(-0.2, 0.2) + Math.PI, {
      room: 19,
      tint: [0.3, 0.06, 0.04],
    });
  }

  const step = (path: [number, number][], i: number) => {
    const [a, b] = [path[Math.max(i - 1, 0)], path[Math.min(i + 1, path.length - 1)]] as const;
    return Math.atan2((b?.[0] ?? 0) - (a?.[0] ?? 0), (b?.[1] ?? 0) - (a?.[1] ?? 0));
  };
  for (const path of paths) {
    path.forEach(([u, v], i) => {
      const along = step(path, i);
      if (path !== road || Math.abs(u) < half + 30) {
        occupied.push([u, v, 2]);
        place('track', u, v, along, { tint: [0.42, 0.35, 0.25] });
        if (i % 4 === 1) light(u + 2.5, v, 3.4);
      }
      for (const side of [-1, 1]) {
        const centre = Math.hypot(u / (1.1 * half), v / 420);
        if (random.next() < 0.25 + centre * 0.5) continue;
        const off = random.between(10, 15);
        const hu = u + side * off * Math.cos(along) + random.between(-2, 2);
        const hv = v - side * off * Math.sin(along) + random.between(-2, 2);
        const level = height(hu, hv);
        if (level < 2.6 || steepness(hu, hv) > 0.28 || !free(hu, hv, 7)) continue;
        const model = random.pick(['house', 'house', 'longhouse', 'hut'] as const);
        const facing =
          along + (random.next() < 0.6 ? 0 : Math.PI / 2) + random.between(-0.15, 0.15);
        place(model, hu, hv, facing, { room: 6.5, scale: random.between(0.85, 1.15) });
        if (random.next() < 0.6) light(hu + 5 * Math.cos(facing), hv - 5 * Math.sin(facing), 2.7);
      }
    });
  }

  // Palms lean over the beach, and trees stand between the houses.
  for (let i = 0; i < 2.33 * half; i++) {
    const [ru, rv] = random.pick(road);
    const beach = i < 0.37 * half;
    const u = beach ? ru + random.between(-6, 6) : random.between(-half - 100, half + 100);
    const v = beach ? rv - random.between(9, 24) : random.between(-60, 480);
    const level = height(u, v);
    const palm = random.next() < (level < 5 ? 1 : level < 12 ? 0.7 : 0.35);
    if (level < 2 || steepness(u, v) > 0.35 || !free(u, v, palm ? 2.5 : 4.5)) continue;
    const green: Color = palm ? [0.05, 0.075, 0.018] : [0.032, 0.058, 0.015];
    place(palm ? 'palm' : 'tree', u, v, random.between(0, 6.3), {
      scale: palm ? random.between(0.75, 1.2) : random.between(0.55, 0.9),
      tint: green.map((c) => c * random.between(0.7, 1.3)) as Color,
      room: palm ? 1.5 : 3,
    });
  }

  // A jetty into the bay, and boats around it.
  const pier = inlandAt(8, 1.2) ?? 0;
  for (let i = 0; i < 6; i++) place('jetty', 8, pier - 2 - 12 * i, 0);
  place('jetty', 8, pier - 69.5, Math.PI / 2);
  for (const v of [pier - 2, pier - 26, pier - 50, pier - 70]) light(9.3, v, 3.6);
  for (let i = 0; i < 90; i++) {
    const [u, v] = [random.between(-half - 30, half + 30), random.between(-OFFSHORE + 40, 40)];
    const depth = -height(u, v);
    const deep = depth > 3.2;
    if (depth < 1 || result.moored.length > 0.087 * half || !free(u, v, deep ? 14 : 7)) continue;
    if (Math.abs(u - 8) < 9 && v > pier - 84) continue;
    if (!deep && random.next() < 0.5) continue;
    const model = deep ? random.pick(['yacht', 'yacht', 'trawler'] as const) : 'dinghy';
    const [scale, tint] = [random.between(0.85, 1.2), random.pick(HULLS)];
    result.moored.push(make(model, u, v, { scale, tint }));
    occupied.push([u, v, deep ? 12 : 5]);
  }
  const [clearX, clearZ] = world(0, 170);
  result.clearing = [clearX, clearZ, half + 130];
  return true;
}
