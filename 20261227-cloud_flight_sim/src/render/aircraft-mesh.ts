import * as affine from '../linear/affine.ts';
import { cross, dot, normalize, subtract, type Vec3 } from '../linear/vec3.ts';
import { clamp } from '../math.ts';

/** Material ids understood by aircraft.wgsl. */
export const Material = {
  Body: 0,
  Wing: 1,
  Fin: 2,
  Metal: 3,
  Interior: 4,
  Exhaust: 5,
  Light: 6,
  Glass: 7,
  Propeller: 8,
  Flame: 9,
  Vapour: 10,
  Pilot: 11,
} as const;
type MaterialId = number;

/** Floats per vertex: position, normal, surface coordinates, material, moving part. */
export const VERTEX_FLOATS = 10;

export type Deflection = { pitch: number; roll: number; yaw: number };
/** A moving part. It turns by `angle` radians about `axis` through `pivot`. */
export type Hinge = { pivot: Vec3; axis: Vec3; angle: (controls: Deflection) => number };
/** A thin trapezoid that casts sun shadows. Its chords run along +z from the leading edge. */
type Caster = { root: Vec3; span: Vec3; rootChord: number; tipChord: number };
/**
 * A body along z that shades the parts around it: an elliptical tube around [x, y], which opens between
 * the first two of `ends` and tapers to nothing between the last two.
 */
type Hull = { centre: [number, number]; size: [number, number]; ends: number[] };
export type Box = { low: Vec3; high: Vec3 };
/** A range of indices, drawn after the opaque parts. */
type Layer = { kind: MaterialId; first: number; count: number; centre: Vec3 };

export type AircraftMesh = {
  vertices: Float32Array<ArrayBuffer>;
  indices: Uint32Array<ArrayBuffer>;
  opaqueCount: number;
  layers: Layer[];
  hinges: Hinge[];
  casters: Caster[];
  hulls: Hull[];
};

type Triangle = [number, number, number];
type Ring = { points: Vec3[]; uv?: [number, number][] };

/** Faces meeting at a sharper angle than this get a hard edge. */
const CREASE = Math.cos(0.7);

export class MeshBuilder {
  readonly #vertices: number[] = [];
  readonly #indices: number[] = [];
  readonly #hinges: Hinge[] = [];
  readonly #casters: Caster[] = [];
  readonly #hulls: Hull[] = [];
  readonly #layers: Layer[] = [];

  /** Adds a moving part and returns the id that its geometry refers to; 0 is the airframe. */
  hinge(hinge: Hinge): number {
    return this.#hinges.push(hinge);
  }

  caster(caster: Caster) {
    this.#casters.push(caster);
  }

  hull(hull: Hull) {
    this.#hulls.push(hull);
  }

  /** Everything added by `build` is translucent. Add all layers after the opaque parts. */
  layer(kind: MaterialId, centre: Vec3, build: () => void) {
    const first = this.#indices.length;
    build();
    this.#layers.push({ kind, first, count: this.#indices.length - first, centre });
  }

  /** Skins and caps a solid through successive cross-sections with equal numbers of points. */
  loft(rings: Ring[], material: MaterialId | ((segment: number) => MaterialId), part = 0) {
    const materialAt = typeof material === 'function' ? material : () => material;
    const points = rings.flatMap((r) => r.points);
    const uv = rings.flatMap((r) => r.uv ?? r.points.map((): [number, number] => [0, 0]));
    const columns = rings[0]?.points.length ?? 0;
    const triangles: Triangle[] = [];
    const materials: MaterialId[] = [];
    const add = (segment: number, ...added: Triangle[]) => {
      triangles.push(...added);
      materials.push(...added.map(() => materialAt(segment)));
    };
    for (let r = 0; r + 1 < rings.length; r++) {
      for (let c = 0; c < columns; c++) {
        const a = r * columns + c;
        const b = r * columns + ((c + 1) % columns);
        add(r, [a, b, a + columns], [b, b + columns, a + columns]);
      }
    }
    for (const end of [0, rings.length - 1]) {
      const ring = end * columns;
      const hub = points.length;
      const mean = (k: 0 | 1 | 2) =>
        points.slice(ring, ring + columns).reduce((sum, p) => sum + p[k], 0) / columns;
      points.push([mean(0), mean(1), mean(2)]);
      uv.push(uv[ring] ?? [0, 0]);
      for (let c = 0; c < columns; c++) {
        const [a, b] = [ring + c, ring + ((c + 1) % columns)];
        add(Math.min(end, rings.length - 2), end === 0 ? [hub, b, a] : [hub, a, b]);
      }
    }
    this.#emit(points, uv, triangles, materials, part);
  }

  /** A smooth sheet through rows of equally many points, for drawing without culling. */
  sheet(rows: Vec3[][], uv: [number, number][][], material: MaterialId) {
    const columns = rows[0]?.length ?? 0;
    const triangles: Triangle[] = [];
    for (let r = 0; r + 1 < rows.length; r++) {
      for (let c = 0; c + 1 < columns; c++) {
        const a = r * columns + c;
        triangles.push([a, a + 1, a + columns], [a + 1, a + columns + 1, a + columns]);
      }
    }
    const materials = triangles.map(() => material);
    this.#addSmooth(rows.flat(), uv.flat(), triangles, materials, 0);
  }

  /** A disc across the z axis, visible from both sides. */
  disc(centre: Vec3, radius: number, material: MaterialId) {
    const segments = 48;
    const points: Vec3[] = [centre];
    const triangles: Triangle[] = [];
    for (let i = 0; i < segments; i++) {
      const a = (i / segments) * 2 * Math.PI;
      points.push([centre[0] + Math.cos(a) * radius, centre[1] + Math.sin(a) * radius, centre[2]]);
      triangles.push([0, 1 + i, 1 + ((i + 1) % segments)]);
    }
    const uv = points.map((): [number, number] => [0, 0]);
    const materials = triangles.map(() => material);
    this.#addSmooth(points, uv, triangles, materials, 0);
    this.#addSmooth(points, uv, triangles.map(flip), materials, 0);
  }

  /** A slender part along z, from rows of z, x, y, half width and half height. */
  fairing(
    rows: number[][],
    material: MaterialId | ((segment: number) => MaterialId),
    { count = 8, power = 2 } = {},
  ) {
    const rings = rows.map(([z = 0, x = 0, y = 0, width = 0, top = 0]) =>
      hoop({ z, x, y, width, top, power }, count),
    );
    this.loft(rings, material);
  }

  box({ low, high }: Box, material: MaterialId) {
    const [x0, y0, z0] = low;
    const [x1, y1, z1] = high;
    const ring = (z: number): Ring => ({
      points: [
        [x0, y0, z],
        [x1, y0, z],
        [x1, y1, z],
        [x0, y1, z],
      ],
    });
    this.loft([ring(z0), ring(z1)], material);
  }

  finish(): AircraftMesh {
    return {
      vertices: new Float32Array(this.#vertices),
      indices: new Uint32Array(this.#indices),
      opaqueCount: this.#layers[0]?.first ?? this.#indices.length,
      layers: this.#layers,
      hinges: this.#hinges,
      casters: this.#casters,
      hulls: this.#hulls,
    };
  }

  /** Turns a closed surface outside out, whichever way its rings were wound. */
  #emit(
    points: Vec3[],
    uv: [number, number][],
    triangles: Triangle[],
    materials: MaterialId[],
    part: number,
  ) {
    const origin = points[0] as Vec3;
    const corner = (i: number) => subtract(points[i] as Vec3, origin);
    const volume = triangles.reduce(
      (sum, [a, b, c]) => sum + dot(corner(a), cross(corner(b), corner(c))),
      0,
    );
    this.#addSmooth(points, uv, volume < 0 ? triangles.map(flip) : triangles, materials, part);
  }

  /** Shades smoothly across edges, except where the surface turns by more than CREASE. */
  #addSmooth(
    points: Vec3[],
    uv: [number, number][],
    triangles: Triangle[],
    materials: MaterialId[],
    part: number,
  ) {
    // Points closer than the grid of 0.2 mm are the same, and get the same whole number.
    const grid = (v: number) => Math.round(v * 5000) + 65536;
    const keys = points.map(([x, y, z]) => (grid(x) * 131072 + grid(y)) * 131072 + grid(z));
    type Face = { corners: Triangle; material: MaterialId; area: Vec3; facing: Vec3 };
    const faces: Face[] = [];
    const around = new Map<number, Face[]>();
    triangles.forEach((corners, i) => {
      const [p, q, r] = corners.map((v) => points[v]) as [Vec3, Vec3, Vec3];
      const area = cross(subtract(q, p), subtract(r, p));
      if (Math.hypot(...area) < 1e-9) return;
      const face = { corners, material: materials[i] as MaterialId, area, facing: normalize(area) };
      faces.push(face);
      for (const v of corners) {
        const list = around.get(keys[v] as number);
        if (!list) around.set(keys[v] as number, [face]);
        else if (!list.includes(face)) list.push(face);
      }
    });

    type Emitted = { material: MaterialId; normal: Vec3; index: number };
    const emitted = points.map((): Emitted[] => []);
    for (const { corners, material, facing } of faces) {
      for (const v of corners) {
        const sum: Vec3 = [0, 0, 0];
        for (const other of around.get(keys[v] as number) ?? []) {
          if (dot(facing, other.facing) < CREASE) continue;
          for (const k of [0, 1, 2] as const) sum[k] += other.area[k];
        }
        const normal = normalize(sum);
        const known = emitted[v] as Emitted[];
        let same = known.find((e) => e.material === material && dot(e.normal, normal) > 1 - 1e-6);
        if (!same) {
          same = { material, normal, index: this.#vertices.length / VERTEX_FLOATS };
          known.push(same);
          this.#vertices.push(...(points[v] as Vec3), ...normal);
          this.#vertices.push(...(uv[v] as [number, number]), material, part);
        }
        this.#indices.push(same.index);
      }
    }
  }
}

const flip = ([a, b, c]: Triangle): Triangle => [a, c, b];

/**
 * Interpolates rows of [position, ...values] with a cubic that never overshoots the given values
 * (Fritsch and Carlson's monotone tangents).
 */
export function interpolate(rows: number[][], at: number): number[] {
  const last = rows.length - 1;
  const i = clamp(rows.findIndex((r) => (r[0] ?? 0) > at) - 1, 0, last - 1);
  const segment = at >= (rows[last]?.[0] ?? 0) ? last - 1 : i;
  const value = (r: number, k: number) => rows[r]?.[k] ?? 0;
  const slope = (r: number, k: number) =>
    (value(r + 1, k) - value(r, k)) / (value(r + 1, 0) - value(r, 0));
  const tangent = (r: number, k: number) => {
    if (r === 0) return slope(0, k);
    if (r === last) return slope(last - 1, k);
    const [a, b] = [slope(r - 1, k), slope(r, k)];
    return a * b <= 0 ? 0 : (2 * a * b) / (a + b);
  };
  const width = value(segment + 1, 0) - value(segment, 0);
  const t = (at - value(segment, 0)) / width;
  const [t2, t3] = [t * t, t * t * t];
  return (rows[0] ?? []).map((_, k) =>
    k === 0
      ? at
      : value(segment, k) * (2 * t3 - 3 * t2 + 1) +
        tangent(segment, k) * width * (t3 - 2 * t2 + t) +
        value(segment + 1, k) * (3 * t2 - 2 * t3) +
        tangent(segment + 1, k) * width * (t3 - t2),
  );
}

/** The rows themselves plus `extra` smoothly interpolated ones between each pair. */
export function refine(rows: number[][], extra: number): number[][] {
  return rows.flatMap((row, i) => {
    const next = rows[i + 1];
    if (!next) return [row];
    const [from = 0, to = 0] = [row[0], next[0]];
    return Array.from({ length: extra + 1 }, (_, j) =>
      j === 0 ? row : interpolate(rows, from + ((to - from) * j) / (extra + 1)),
    );
  });
}

type Hoop = {
  z: number;
  x?: number;
  y: number;
  width: number;
  top: number;
  bottom?: number;
  power?: number;
  belly?: number;
  /** Shears the hoop: metres that its top edge lies ahead of its centre. */
  rake?: number;
};

/**
 * Cross-section of a body: two superelliptic halves above and below y. A power of 2 gives an
 * ellipse, more a box, less a sharp-edged lens.
 */
export function hoop(shape: Hoop, count = 40): Ring {
  const { z, x = 0, y, width, top, bottom = top, power = 2.2, belly = power, rake = 0 } = shape;
  return {
    points: Array.from({ length: count }, (_, i): Vec3 => {
      const a = (i / count) * 2 * Math.PI;
      const c = Math.cos(a);
      const s = Math.sin(a);
      const round = 2 / (s < 0 ? belly : power);
      const across = Math.sign(c) * Math.abs(c) ** round;
      const upward = Math.sign(s) * Math.abs(s) ** round;
      return [x + width * across, y + (s < 0 ? bottom : top) * upward, z - rake * upward];
    }),
  };
}

export function ellipsoid([x, y, z]: Vec3, [rx, ry, rz]: Vec3, count = 16): Ring[] {
  return Array.from({ length: count / 2 + 1 }, (_, i) => {
    const a = (i / (count / 2)) * Math.PI;
    const r = Math.max(Math.sin(a), 1e-3);
    return hoop({ z: z - Math.cos(a) * rz, x, y, width: rx * r, top: ry * r, power: 2 }, count);
  });
}

/** Chordwise positions at which wings are sampled, denser around the leading edge. */
const CHORDWISE = [0, 0.003, 0.012, 0.035, 0.08, 0.16, 0.28, 0.45, 0.7, 1];
/** Half thickness of a NACA four-digit section of unit thickness, with a blunt trailing edge. */
const airfoil = (x: number) =>
  0.015 * x +
  5 * (0.2969 * Math.sqrt(x) - 0.126 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4);

export type Surface = {
  /** Where the span starts, seen from behind. */
  root: [number, number];
  /** Unit vector from root to tip, seen from behind. */
  axis: [number, number];
  /** Rows of [distance along the span, z of the leading edge, of the trailing edge, thickness]. */
  ribs: number[][];
  /** Thickness of the lower side relative to the upper one. */
  belly?: number;
};

/** Point on the mean plane of a surface, at a chord fraction and a distance along the span. */
export function onSurface({ root, axis, ribs }: Surface, chord: number, span: number): Vec3 {
  const [, lead = 0, trail = 0] = interpolate(ribs, span);
  return [root[0] + axis[0] * span, root[1] + axis[1] * span, lead + (trail - lead) * chord];
}

/** The part of a lifting surface within a range of chord fractions and distances along the span. */
export function slab(surface: Surface, chord: [number, number], span: [number, number]): Ring[] {
  const { axis, ribs, belly = 1 } = surface;
  const side = axis[0] < 0 ? -1 : 1;
  const normal = [-axis[1] * side, axis[0] * side] as const;
  const within = (values: number[], [from, to]: [number, number]) => [
    from,
    ...values.filter((v) => v > from + 1e-3 && v < to - 1e-3),
    to,
  ];
  const chordwise = within(CHORDWISE, chord);
  const spans = within(
    ribs.map(([s = 0]) => s),
    span,
  );
  return spans.map((s) => {
    const [, , , thickness = 0] = interpolate(ribs, s);
    const point = (x: number, scale: number): Vec3 => {
      const [px, py, pz] = onSurface(surface, x, s);
      const half = airfoil(x) * thickness * scale;
      return [px + normal[0] * half, py + normal[1] * half, pz];
    };
    const loop = [
      ...chordwise.toReversed().map((x) => [x, 1] as const),
      ...chordwise.map((x) => [x, -belly] as const),
    ];
    return {
      points: loop.map(([x, scale]) => point(x, scale)),
      uv: loop.map(([x]): [number, number] => [x, s]),
    };
  });
}

/** Axis of a control surface that starts at a chord fraction, pointing right or up. */
export function hingeLine(
  surface: Surface,
  chord: number,
  [from, to]: [number, number],
): Pick<Hinge, 'pivot' | 'axis'> {
  const pivot = onSurface(surface, chord, from);
  const axis = normalize(subtract(onSurface(surface, chord, to), pivot));
  return { pivot, axis: axis[0] + axis[1] < 0 ? [-axis[0], -axis[1], -axis[2]] : axis };
}

/** Transform of a moving part within the aircraft. */
export function deflect({ pivot, axis, angle }: Hinge, controls: Deflection) {
  return affine.rotationAbout(pivot, axis, angle(controls));
}

/** Width of the gaps around control surfaces: metres along the span, and a fraction of the chord. */
export const GAP = 0.012;

/** Someone in a helmet, whose head turns with the stick, and a seat that ends `lean` metres behind. */
export function addPilot(mesh: MeshBuilder, [x, y, z]: Vec3, lean: number) {
  const head = mesh.hinge({
    pivot: [x, y, z],
    axis: [0, 1, 0],
    angle: ({ roll, yaw }) => -0.7 * roll - 0.3 * yaw,
  });
  mesh.loft(ellipsoid([x, y, z], [0.135, 0.155, 0.16], 20), Material.Pilot, head);
  mesh.loft(ellipsoid([x, y - 0.08, z - 0.11], [0.06, 0.065, 0.08], 8), Material.Interior, head);
  mesh.loft(ellipsoid([x, y - 0.36, z + 0.08], [0.27, 0.24, 0.17], 14), Material.Pilot);
  for (const side of [-1, 1]) {
    mesh.loft(
      ellipsoid([x + side * 0.24, y - 0.42, z - 0.08], [0.075, 0.09, 0.24], 8),
      Material.Pilot,
    );
  }
  const seat = [
    [0.12, 0.17],
    [0.2, 0.2],
    [0.32, 0.2],
    [0.36, 0.16],
  ].map(([aft = 0, r = 0]) => [z + lean + aft, x, y - 0.32, r, 0.24 + r]);
  mesh.fairing(seat, Material.Interior, { count: 16, power: 5 });
}
