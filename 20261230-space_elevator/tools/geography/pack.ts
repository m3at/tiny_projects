/**
 * Packs Natural Earth into assets/earth/geography.bin, see src/earth/geography.ts.
 *
 *   node tools/geography/pack.ts <directory>
 *
 * The directory has one unpacked archive per folder: ne_10m_land, ne_10m_lakes, ne_10m_reefs,
 * ne_10m_rivers_lake_centerlines, ne_10m_geography_regions_polys, ne_10m_geography_regions_elevation_points and
 * ne_10m_populated_places_simple, from https://naturalearth.s3.amazonaws.com/10m_physical/ and 10m_cultural/.
 */
import { writeFileSync } from 'node:fs';
import { bend, KINDS, type Position, STEPS, toMap, unpack } from '../../src/earth/geography.ts';
import { EXTRA_PEAKS, EXTRA_REGIONS, REGIONS } from './regions.ts';
import { type Point, readShapes } from './shapefile.ts';

const directory = process.argv[2];
if (!directory) throw new Error('usage: node tools/geography/pack.ts <directory>');
const load = (name: string) => readShapes(`${directory}/ne_10m_${name}`);

const bytes: number[] = [];
function put(value: number) {
  let rest = value;
  while (rest > 127) {
    bytes.push((rest % 128) + 128);
    rest = Math.floor(rest / 128);
  }
  bytes.push(rest);
}
const putSigned = (n: number) => put(n < 0 ? -2 * n - 1 : 2 * n);
const cursor: Position = [0, 0];
function putPosition([x, y]: Position) {
  putSigned(x - cursor[0]);
  putSigned(y - cursor[1]);
  cursor[0] = x;
  cursor[1] = y;
}
function putLines(lines: Position[][]) {
  put(lines.length);
  for (const line of lines) {
    put(line.length);
    line.forEach(putPosition);
  }
}

/** What may be left out gets larger towards the limb, by up to five times. */
const coarseness = ([x, y]: Position) => 1 + 4 * (Math.hypot(x, y) / STEPS / 5) ** 3;

/** Douglas-Peucker, for an open line. */
function simplify(line: Position[], tolerance: number): Position[] {
  const keep = new Set([0, line.length - 1]);
  const stack: [number, number][] = [[0, line.length - 1]];
  for (let span = stack.pop(); span; span = stack.pop()) {
    const [a, b] = span;
    const [p, q] = [line[a] as Position, line[b] as Position];
    const [dx, dy] = [q[0] - p[0], q[1] - p[1]];
    const length = Math.hypot(dx, dy);
    let [far, at] = [tolerance, -1];
    for (let i = a + 1; i < b; i++) {
      const [x, y] = line[i] as Position;
      const t =
        length === 0
          ? 0
          : Math.max(0, Math.min(1, ((x - p[0]) * dx + (y - p[1]) * dy) / length ** 2));
      const away = Math.hypot(x - p[0] - t * dx, y - p[1] - t * dy) / coarseness([x, y]);
      if (away > far) [far, at] = [away, i];
    }
    if (at < 0) continue;
    keep.add(at);
    stack.push([a, at], [at, b]);
  }
  return [...keep].sort((a, b) => a - b).map((i) => line[i] as Position);
}

const area = (ring: Position[]) =>
  Math.abs(
    ring.reduce((sum, [x, y], i) => {
      const [u, v] = ring[(i + 1) % ring.length] as Position;
      return sum + x * v - u * y;
    }, 0),
  ) / 2;

/** To the bent plane, with points between those that are far apart, as straight lines do not stay straight there. */
function project(line: Point[]): Position[] {
  const dense: Position[] = [];
  line.forEach(([x, y], i) => {
    const [u, v] = line[i + 1] ?? [x, y];
    const parts = Math.max(1, Math.ceil(Math.hypot(u - x, v - y)));
    for (let k = 0; k < parts; k++) {
      dense.push(bend(toMap(x + ((u - x) * k) / parts, y + ((v - y) * k) / parts)));
    }
  });
  return dense;
}

const round = (line: Position[]) =>
  line
    .map(([x, y]): Position => [Math.round(x), Math.round(y)])
    .filter(([x, y], i, all) => i === 0 || x !== all[i - 1]?.[0] || y !== all[i - 1]?.[1]);

function ring(line: Point[], tolerance: number, smallest: number): Position[] {
  const dense = project(line);
  if (area(dense) < smallest * coarseness(dense[0] as Position) ** 2) return [];
  // Split where it is farthest from its beginning, as a closed line has no length.
  const [x, y] = dense[0] as Position;
  const away = dense.map(([u, v]) => Math.hypot(u - x, v - y));
  const half = away.indexOf(Math.max(...away));
  const kept = [
    ...simplify(dense.slice(0, half + 1), tolerance),
    ...simplify(dense.slice(half), tolerance).slice(1),
  ];
  const whole = round(kept);
  if (whole.length > 1 && whole[0]?.join() === whole.at(-1)?.join()) whole.pop();
  return whole.length > 2 ? whole : [];
}

/** In the order of nearest neighbours, which makes for small steps. */
function chain<T>(items: T[], where: (item: T) => Position): T[] {
  const rest = [...items];
  const sorted: T[] = [];
  let [x, y] = [0, 0];
  while (rest.length > 0) {
    let [best, at] = [Infinity, 0];
    rest.forEach((item, i) => {
      const [u, v] = where(item);
      const d = Math.abs(u - x) + Math.abs(v - y);
      if (d < best) [best, at] = [d, i];
    });
    const [next] = rest.splice(at, 1) as [T];
    [x, y] = where(next);
    sorted.push(next);
  }
  return sorted;
}

const visible = ([x, y]: Point, limit = -0.04) =>
  Math.cos((y * Math.PI) / 180) * Math.cos(((x - 73.5) * Math.PI) / 180) > limit;
const first = (line: Position[]) => line[0] as Position;
const some = (line: Position[]) => line.length > 0;
const section = (name: string, from: number) => console.log(name.padEnd(8), bytes.length - from);

let from = bytes.length;
const land = load('land').flatMap(({ parts }) =>
  parts.filter((part) => part.some((p) => visible(p))),
);
putLines(chain(land.map((part) => ring(part, 0.9, 4)).filter(some), first));
section('land', from);

from = bytes.length;
const lakes = load('lakes').flatMap(({ parts }) =>
  parts.slice(0, 1).filter((part) => part.some((p) => visible(p))),
);
putLines(chain(lakes.map((part) => ring(part, 1.2, 60)).filter(some), first));
section('lakes', from);

from = bytes.length;
const reefs = load('reefs').flatMap(({ parts }) =>
  parts.filter((part) => visible(part[0] as Point)),
);
putLines(
  chain(
    reefs.map((part) => round(simplify(project(part), 1.5))).filter((l) => l.length > 1),
    first,
  ),
);
section('reefs', from);

from = bytes.length;
const rivers = load('rivers_lake_centerlines')
  .filter(({ properties }) => Number(properties.scalerank) <= 3)
  .flatMap(({ parts }) => parts.filter((part) => part.some((p) => visible(p, 0.05))));
putLines(
  chain(
    rivers.map((part) => round(simplify(project(part), 2.5))).filter((l) => l.length > 1),
    first,
  ),
);
section('rivers', from);

from = bytes.length;
const shapes = load('geography_regions_polys');
const regions = [
  ...REGIONS.flatMap(([name, kind, base, peak]) => {
    const found = shapes.filter(
      ({ properties, parts }) => properties.name === name && parts.flat().some((p) => visible(p)),
    );
    if (found.length === 0) throw new Error(`no region "${name}"`);
    // The outline alone: holes and outlying bits are lost anyway on maps that ground_bake.wgsl softens over 26 km.
    return found.flatMap(({ parts }) =>
      parts.slice(0, 1).map((outline) => ({ kind, base, peak, outline })),
    );
  }),
  ...EXTRA_REGIONS.map(([kind, base, peak, outline]) => ({
    kind,
    base,
    peak,
    outline: [...outline, outline[0] as Point],
  })),
];
const outlines = regions
  .map((region) => ({ ...region, ring: ring(region.outline, 14, 0) }))
  .filter((r) => some(r.ring));
put(outlines.length);
for (const { kind, base, peak, ring } of outlines) {
  put(KINDS.indexOf(kind));
  put(Math.round(base / 50));
  put(Math.round(peak / 50));
  put(ring.length);
  ring.forEach(putPosition);
}
section('regions', from);

from = bytes.length;
const whole = ([x, y]: Point) => round([bend(toMap(x, y))])[0] as Position;
const peaks = [
  ...load('geography_regions_elevation_points').map(({ parts, properties }) => ({
    point: parts[0]?.[0] as Point,
    height: Number(properties.elevation),
  })),
  ...EXTRA_PEAKS.map(([x, y, height]) => ({ point: [x, y] as Point, height })),
]
  .filter(({ point, height }) => visible(point) && height > 800)
  .map(({ point, height }) => ({ at: whole(point), height }));
put(peaks.length);
for (const { at, height } of chain(peaks, (peak) => peak.at)) {
  putPosition(at);
  put(Math.round(height / 50));
}
section('peaks', from);

from = bytes.length;
const cities = load('populated_places_simple')
  .map(({ parts, properties }) => ({
    point: parts[0]?.[0] as Point,
    people: Number(properties.pop_max),
  }))
  .filter(({ point, people }) => visible(point) && people > 12000)
  .map(({ point, people }) => ({
    at: whole(point),
    size: Math.round(4 * Math.log2(people / 1000)),
  }));
put(cities.length);
for (const { at, size } of chain(cities, (city) => city.at)) {
  putPosition(at);
  put(size);
}
section('cities', from);

const packed = Uint8Array.from(bytes);
const { land: coasts } = unpack(packed);
console.log('total   ', packed.length, `${coasts.length} coasts, ${coasts.flat().length} points`);
writeFileSync(new URL('../../assets/earth/geography.bin', import.meta.url), packed);
