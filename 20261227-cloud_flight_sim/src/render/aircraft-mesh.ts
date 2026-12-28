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

export type Deflection = {
  pitch: number;
  roll: number;
  yaw: number;
  /** How far the doors of the water tanks are open, and the probes that fill them are out, from 0 to 1. */
  doors: number;
  probes: number;
};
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
  /** Centre and radius of each, and how many blades it has. */
  propellers: number[][];
  blades: number;
  /** Where the right wingtip sheds its vortex: metres to the right and up. */
  tip: [number, number];
};

type Triangle = [number, number, number];
export type Ring = { points: Vec3[]; uv?: [number, number][] };

/** Metres between the ends of a control surface and the wing. */
const GAP = 0.012;

/** Faces meeting at a sharper angle than this get a hard edge. */
const CREASE = Math.cos(0.7);

export class MeshBuilder {
  readonly #vertices: number[] = [];
  readonly #indices: number[] = [];
  readonly #hinges: Hinge[] = [];
  readonly layers: Layer[] = [];
  readonly casters: Caster[] = [];
  readonly hulls: Hull[] = [];
  readonly propellers: number[][] = [];
  blades = 3;
  tip: [number, number] = [0, 0];

  /** Adds a moving part and returns the id that its geometry refers to; 0 is the airframe. */
  hinge(hinge: Hinge): number {
    return this.#hinges.push(hinge);
  }

  /** Everything added by `build` is translucent. Add all layers after the opaque parts. */
  layer(kind: MaterialId, centre: Vec3, build: () => void) {
    const first = this.#indices.length;
    build();
    this.layers.push({ kind, first, count: this.#indices.length - first, centre });
  }

  /** The disc that turning blades blur into. Like all layers, it comes after the opaque parts. */
  propeller(centre: Vec3, radius: number) {
    const [x, y, z] = centre;
    this.propellers.push([...centre, radius]);
    const face = [z, x, y, radius, radius];
    this.layer(Material.Propeller, centre, () =>
      this.fairing([face, face], Material.Propeller, { count: 48 }),
    );
  }

  /** Skins and caps a solid through successive cross-sections with equal numbers of points. */
  loft(
    rings: Ring[],
    material: MaterialId | ((segment: number, column: number) => MaterialId),
    part = 0,
  ) {
    const materialAt = typeof material === 'function' ? material : () => material;
    const points = rings.flatMap((r) => r.points);
    const uv = rings.flatMap((r) => r.uv ?? r.points.map((): [number, number] => [0, 0]));
    const columns = rings[0]?.points.length ?? 0;
    const triangles: Triangle[] = [];
    const materials: MaterialId[] = [];
    const add = (segment: number, column: number, ...added: Triangle[]) => {
      triangles.push(...added);
      materials.push(...added.map(() => materialAt(segment, column)));
    };
    for (let r = 0; r + 1 < rings.length; r++) {
      for (let c = 0; c < columns; c++) {
        const a = r * columns + c;
        const b = r * columns + ((c + 1) % columns);
        add(r, c, [a, b, a + columns], [b, b + columns, a + columns]);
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
        add(Math.min(end, rings.length - 2), c, end === 0 ? [hub, b, a] : [hub, a, b]);
      }
    }
    this.#emit(points, uv, triangles, materials, part);
  }

  /** A smooth sheet through rows of equally many points, for drawing without culling. */
  sheet(
    rows: Vec3[][],
    material: MaterialId,
    uv = rows.map((row) => row.map((): [number, number] => [0, 0])),
  ) {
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

  /** A part along z, from rows of z, x, y, half width, half height and, if it varies, squareness. */
  fairing(
    rows: number[][],
    material: MaterialId | ((segment: number) => MaterialId),
    { count = 8, power = 2, part = 0 } = {},
  ) {
    const rings = rows.map(([z = 0, x = 0, y = 0, width = 0, top = 0, own = power]) =>
      hoop({ z, x, y, width, top, power: own }, count),
    );
    this.loft(rings, material, part);
  }

  /**
   * A wing or a fin with a control surface behind a fraction `hinge` of its chord, between two distances along
   * the span. In shadows, a trapezoid stands for it, which reaches `reach` and has the `chords`.
   */
  foil(
    surface: Surface,
    material: MaterialId,
    hinge: number,
    [inner, outer]: [number, number],
    angle: Hinge['angle'],
    shade?: { reach: Vec3; chords: [root: number, tip: number] },
  ) {
    const [start = 0, tip = 0] = [surface.ribs[0]?.[0], surface.ribs.at(-1)?.[0]];
    const flap = this.hinge({ ...hingeLine(surface, hinge, [inner, outer]), angle });
    this.loft(slab(surface, [0, 1], [start, inner]), material);
    this.loft(slab(surface, [0, hinge], [inner, outer]), material);
    this.loft(slab(surface, [hinge + 0.003, 1], [inner + GAP, outer - GAP]), material, flap);
    this.loft(slab(surface, [0, 1], [outer, tip]), material);
    if (!shade) return;
    const [rootChord, tipChord] = shade.chords;
    this.casters.push({ root: onSurface(surface, 0, 0), span: shade.reach, rootChord, tipChord });
  }

  box([x0, y0, z0]: Vec3, [x1, y1, z1]: Vec3, material: MaterialId) {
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
      ...this,
      vertices: new Float32Array(this.#vertices),
      indices: new Uint32Array(this.#indices),
      opaqueCount: this.layers[0]?.first ?? this.#indices.length,
      hinges: this.#hinges,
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
function hingeLine(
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

/** Rows of x, height, z, half width and half depth, relative to the head: a body from the hips to the neck. */
const TRUNK = [
  [0, -0.7, 0.07, 0.17, 0.12],
  [0, -0.52, 0.08, 0.14, 0.1],
  [0, -0.4, 0.06, 0.155, 0.115],
  [0, -0.29, 0.045, 0.175, 0.115],
  [0, -0.215, 0.05, 0.16, 0.08],
  [0, -0.18, 0.05, 0.09, 0.062],
  [0, -0.155, 0.045, 0.054, 0.056],
  [0, -0.06, 0.02, 0.05, 0.055],
];
/** From the shoulder to the hand on the controls, and from the hip to the knee. */
const ARM = [
  [0.12, -0.2, 0.05, 0.03, 0.03],
  [0.165, -0.212, 0.048, 0.044, 0.048],
  [0.186, -0.25, 0.042, 0.056, 0.06],
  [0.2, -0.45, -0.025, 0.044, 0.048],
  [0.195, -0.475, -0.08, 0.041, 0.042],
  [0.15, -0.42, -0.22, 0.033, 0.033],
  [0.125, -0.38, -0.31, 0.026, 0.026],
  [0.12, -0.37, -0.35, 0.036, 0.038],
  [0.12, -0.36, -0.39, 0.03, 0.03],
];
const LEG = [
  [0.09, -0.66, 0.05, 0.08, 0.08],
  [0.11, -0.6, -0.42, 0.06, 0.065],
];

/** Someone with a headset, in a cap or a helmet, whose head turns with the stick and whose hands hold it. */
export function addCrew(mesh: MeshBuilder, [x, y, z]: Vec3, helmet = false) {
  const limb = (rows: number[][], side = 1) => {
    const rings = rows.map(([across = 0, up = 0, aft = 0, width = 0, depth = 0], i) => {
      const [from, to] = [rows[i - 1] ?? rows[i], rows[i + 1] ?? rows[i]];
      const [, rise, run] = normalize(subtract(to as unknown as Vec3, from as unknown as Vec3));
      const points = Array.from({ length: 14 }, (_, k): Vec3 => {
        const angle = (k * Math.PI) / 7;
        const out = depth * Math.sin(angle);
        return [x + side * across + width * Math.cos(angle), y + up - out * run, z + aft + out * rise]; // biome-ignore format: a point
      });
      return { points };
    });
    mesh.loft(rings, Material.Pilot);
  };
  const head = mesh.hinge({
    pivot: [x, y, z],
    axis: [0, 1, 0],
    angle: ({ roll, yaw }) => -0.7 * roll - 0.3 * yaw,
  });
  const blob = (at: Vec3, size: Vec3, count = 12) =>
    mesh.loft(ellipsoid([x + at[0], y + at[1], z + at[2]], size, count), Material.Pilot, head);
  blob([0, 0, 0], [0.083, 0.125, 0.105], 20);
  if (helmet) blob([0, 0.03, 0.015], [0.115, 0.12, 0.135], 20);
  else blob([0, 0.055, -0.12], [0.068, 0.011, 0.075]);
  limb(TRUNK);
  for (const side of [-1, 1]) {
    blob([side * (helmet ? 0.11 : 0.09), -0.01, 0.01], [0.026, 0.045, 0.038]);
    limb(ARM, side);
    limb(LEG, side);
  }
  const seat = [
    [0.17, 0.14, 0.4],
    [0.22, 0.19, 0.45],
    [0.29, 0.19, 0.45],
    [0.33, 0.14, 0.4],
  ].map(([aft = 0, width = 0, height = 0]) => [z + aft, x, y - 0.42, width, height]);
  mesh.fairing(seat, Material.Pilot, { count: 20, power: 4 });
}
