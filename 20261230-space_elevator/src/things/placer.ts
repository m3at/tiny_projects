import { cross, dot, normalize, scale, subtract, type Vec3 } from '../linear/vec3.ts';
import { seaLevel } from '../sim/earth.ts';
import type { View } from '../world.ts';
import { apply, type Matrix } from './matrix.ts';
import type { Asset, Batch, Mesh } from './meshes.ts';
import type { ShadowView } from './shadows.ts';

/** Floats of an `Object` in solids.wgsl. */
const OBJECT = 24;
const MOST_OBJECTS = 4096;
/** Added to the thing for its images in the water, as in solids.wgsl. */
const IMAGE = 16;
/**
 * Pixels per metre above which it takes all triangles. Below, chamfers are thinner than a pixel, and small triangles
 * are costly: pixels along their edges are shaded once for each.
 */
const FINE: Record<Asset, number> = { climber: 250, port: 70, station: 26, space: 60 };

const noBatches = () => ({
  solid: [] as Batch[],
  image: [] as Batch[],
  glass: [] as Batch[],
  /** For the wide shadow map, and for the close one. */
  shadows: [[], []] as [Batch[], Batch[]],
});

export type Placement = {
  /** Where the origin of the asset is, relative to the camera. */
  at: Vec3;
  /** Entry of `thingLight` in light.wgsl. */
  thing: number;
  /** Moves an instance from the place that it was modelled in. */
  pose?: (m: Matrix, instance: number) => Matrix;
  casts?: boolean;
  /** Draws its image in the water instead. */
  mirrored?: boolean;
  /** From 0 to 1, for what no longer lies where its light was baked. */
  afloat?: number;
};

/** Collects what is in view, and what casts shadows into it, for the GPU to draw. */
export class Placer {
  batches = noBatches();
  readonly data = new Float32Array(MOST_OBJECTS * OBJECT);
  #count = 0;
  #afloat = 0;
  #poses: Matrix[] = [];
  #eye: Vec3 = [0, 0, 0];
  #forward: Vec3 = [0, 0, 1];
  /** Planes through the camera around the image: their normals, inwards. */
  #sides: Vec3[] = [];
  #pixels = 1;
  #shadows?: ShadowView;

  /** Forgets everything, for another image. */
  begin({ eye, forward, up, fov }: View, aspect: number, shadows: ShadowView) {
    this.batches = noBatches();
    this.#count = 0;
    this.#eye = eye;
    this.#shadows = shadows;
    const f = normalize(forward);
    const right = normalize(cross(f, up));
    const top = cross(right, f);
    this.#forward = f;
    const y = lens(fov, aspect);
    this.#pixels = innerHeight / (2 * y);
    const x = y * aspect;
    const side = (axis: Vec3, t: number, sign: number) =>
      normalize([0, 1, 2].map((i) => (f[i] as number) * t + sign * (axis[i] as number)) as Vec3);
    this.#sides = [side(right, x, 1), side(right, x, -1), side(top, y, 1), side(top, y, -1)];
  }

  /** The part of `data` that is in use. */
  get used() {
    return this.#count * OBJECT;
  }

  add(mesh: Mesh, { at, thing, pose, casts = true, mirrored = false, afloat = 0 }: Placement) {
    const glass = mesh.layer === 'glass';
    const near: number[] = [];
    const far: number[] = [];
    const casting: [number[], number[]] = [[], []];
    this.#afloat = afloat;
    this.#poses = mesh.instances.map((m, i) => pose?.(m, i) ?? m);
    this.#poses.forEach((m, i) => {
      const c = apply(m, mesh.centre);
      const p: Vec3 = [c[0] + at[0], c[1] + at[1], c[2] + at[2]];
      if (casts && !glass) {
        for (const map of [0, 1] as const) {
          if (this.#shadows?.reaches(map, p, mesh.radius)) casting[map].push(i);
        }
      }
      if (mirrored) p[1] = this.#underWater(m, at, p[1]);
      if (!this.#sees(p, mesh.radius)) return;
      const distance = Math.max(Math.hypot(...p) - mesh.radius * 0.5, 0.1);
      // Images in the water are never sharp.
      const fine = !mesh.twin || (!mirrored && this.#pixels / distance > FINE[mesh.asset]);
      (fine ? near : far).push(i);
    });
    const simple = mesh.twin ?? mesh;
    const layer = this.batches[mirrored ? 'image' : glass ? 'glass' : 'solid'];
    if (mirrored) this.#nearestFirst(far, simple, at);
    this.#write(layer, mesh, near, at, thing, mirrored);
    this.#write(layer, simple, far, at, thing, mirrored);
    const detailed = this.#shadows?.detailed ? mesh : simple;
    this.#write(this.batches.shadows[0], simple, casting[0], at, thing, false);
    this.#write(this.batches.shadows[1], detailed, casting[1], at, thing, false);
  }

  /** The height of an image, for what is `y` above the camera. Boats far out lie lower than the port. */
  #underWater(m: Matrix, at: Vec3, y: number) {
    const [x, eye, z] = this.#eye;
    return 2 * (seaLevel(Math.hypot(m[9] + at[0] + x, m[11] + at[2] + z)) - eye) - y;
  }

  #sees(p: Vec3, radius: number) {
    return dot(p, this.#forward) > -radius && this.#sides.every((n) => dot(p, n) > -radius);
  }

  /** Images blend with the sea, and hide each other only if those in front come first. */
  #nearestFirst(which: number[], mesh: Mesh, at: Vec3) {
    const away = (i: number) => {
      const [x, , z] = apply(this.#poses[i] as Matrix, mesh.centre);
      return Math.hypot(x + at[0], z + at[2]);
    };
    which.sort((a, b) => away(a) - away(b));
  }

  #write(
    batches: Batch[],
    mesh: Mesh,
    which: number[],
    at: Vec3,
    thing: number,
    mirrored: boolean,
  ) {
    const first = this.#count;
    for (const i of which) {
      if (this.#count >= MOST_OBJECTS) {
        if (import.meta.env.DEV) console.warn(`more than ${MOST_OBJECTS} objects`);
        break;
      }
      const m = this.#poses[i] as Matrix;
      const flip = mirrored ? -1 : 1;
      const y = m[10] + at[1];
      this.data.set(
        [
          ...[m[0], m[3], m[6], m[9] + at[0]],
          ...[flip * m[1], flip * m[4], flip * m[7], mirrored ? this.#underWater(m, at, y) : y],
          ...[m[2], m[5], m[8], m[11] + at[2]],
          ...mesh.low,
          i,
          ...mesh.size,
          thing + (mirrored ? IMAGE : 0),
          ...mesh.uv,
          mesh.layer === 'room' ? 1 + this.#afloat : 0,
        ],
        this.#count * OBJECT,
      );
      this.#count++;
    }
    const count = this.#count - first;
    if (count) batches.push({ mesh, first, count });
  }
}

/** Half of what the image shows upwards, at a distance of 1. On an upright screen it is wider, as in `basisOf` of renderer.ts. */
export const lens = (fov: number, aspect: number) =>
  Math.tan(fov / 2) * Math.max(1, (1.3 / aspect) ** 0.6);
/** Metres of the camera above the sea around it. */
export const aboveSea = ({ eye: [x, y, z] }: View) => y - seaLevel(Math.hypot(x, z));
/** From the camera to a place on the axis of the ribbon. */
export const onRibbon = ({ eye }: View, height: number): Vec3 => subtract([0, height, 0], eye);
export const ahead = ({ forward }: View, distance: number) => scale(normalize(forward), distance);
