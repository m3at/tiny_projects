import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { clamp, lerp } from '../math.ts';
import { GRAVITY } from './control.ts';

/** A boat hull with a step, in metres from the centre of gravity: +y up, -z nose. */
export type Hull = {
  /** Height of the keel at the step, and of the water around the hull when it rests with empty tanks. */
  keel: number;
  waterline: number;
  /** Where the hull starts, has its step and ends. */
  bow: number;
  step: number;
  stern: number;
  /** Width between the chines. */
  beam: number;
  /** Speed in m/s below which assist puts it on the water, and above which it takes off. */
  landing: number;
  patches: Patch[];
  /** Cubic metres of water that the patches push aside at rest. */
  volume: number;
};

/** A piece of the bottom that meets the water on its own. */
type Patch = {
  /** Its lowest point. */
  at: Vec3;
  /** Direction that the water pushes it in, a unit vector: a bow is pushed back as well as up. */
  normal: Vec3;
  /** Seen from below, once the water reaches the chines, which are `chine` above the lowest point. */
  area: number;
  chine: number;
  length: number;
};

/** The surface of the sea or land around a place, as a plane: waves shorter than a hull do not count. */
export type Plane = {
  /** World position in metres that the height belongs to. */
  x: number;
  z: number;
  height: number;
  /** Rise per metre along x and z. */
  slope: [x: number, z: number];
};

/** Kilograms per cubic metre. */
const WATER = 1000;
/** Lift coefficient per radian of a planing bottom, sideways grip of a keel, and friction. */
const PLANING = 0.7;
const GRIP = 1;
const FRICTION = 0.002;
/** Waves that a bobbing hull sends out take as much of its motion as a stream of this speed in m/s. */
const RADIATION = 1;
/** Drag at the speed where the hull has to climb its own bow wave, as a share of the weight. */
const HUMP = 0.17;
/** Drag of the spray that a planing hull throws up, as a share of the weight. */
const SPRAY = 0.04;
/** Depth in metres to which a resting hull sinks into sand, and how fast that dampens it, per second. */
const SAND = 0.06;
/** Friction of sand, and how much a hull that ploughs through it adds per m/s. */
const SLIDING = { still: 0.2, moving: 0.04 };

/** Water that a V-shaped bottom pushes aside per square metre when it is `depth` metres deep. */
const displaced = (depth: number, chine: number) =>
  depth < chine ? (depth * depth) / (2 * chine) : depth - chine / 2;

/** Divides a hull and the pairs of floats that keep it upright, given on the right, into patches that balance at rest. */
export function boat({
  floats,
  ...shape
}: Omit<Hull, 'patches' | 'volume'> & { floats: { at: Vec3; area: number }[] }): Hull {
  const { keel, waterline, bow, step, stern, beam } = shape;
  const draft = waterline - keel;
  const fore = step - bow;
  const chine = beam * 0.22;
  /** `raised` is a share of the draft, and `rise` the angle of the bottom, positive towards the bow. */
  const pair = (z: number, raised: number, rise: number, length: number): Patch[] =>
    [-1, 1].map((side) => ({
      at: [(side * beam) / 4, keel + raised * draft, z],
      normal: [0, Math.cos(rise), Math.sin(rise)],
      area: (beam / 2) * length,
      chine,
      length,
    }));
  const front = [
    ...pair(bow * 0.75, 0.85, 0.25, fore * 0.25),
    ...pair(lerp(step, bow, 0.45), 0.06, 0.04, fore * 0.45),
    ...pair(step - fore * 0.06, 0, 0, fore * 0.3),
    ...floats.flatMap(({ at: [x, y, z], area }) =>
      [-x, x].map(
        (x): Patch => ({
          at: [x, y, z],
          normal: [0, Math.cos(0.12), Math.sin(0.12)],
          area,
          chine: 0.15,
          length: Math.sqrt(area) * 1.5,
        }),
      ),
    ),
  ];
  const volume = ({ at, area, chine }: Patch) =>
    area * displaced(Math.max(waterline - at[1], 0), chine);
  const sum = (patches: Patch[], arm: (patch: Patch) => number) =>
    patches.reduce((total, patch) => total + volume(patch) * arm(patch), 0);
  // The part behind the step is as long as it takes to float level.
  const aft = pair(lerp(step, stern, 0.4), 0.35, -0.14, 1);
  const length = -sum(front, ({ at }) => at[2]) / sum(aft, ({ at }) => at[2]);
  const patches = [...front, ...pair(lerp(step, stern, 0.4), 0.35, -0.14, length)];
  return { ...shape, patches, volume: sum(patches, () => 1) };
}

/** Height of a plane at a world position. */
export const heightAt = ({ x, z, height, slope }: Plane, [px, , pz]: Readonly<Vec3>) =>
  height + slope[0] * (px - x) + slope[1] * (pz - z);

/** Steepest slope that the land may have. */
const STEEPEST = 1;

/**
 * Learns the slope of the land from the heights that an aircraft passes over, so along its way only.
 * `known` is what came out for the place before.
 */
export function learnSlope(known: Plane | undefined, x: number, z: number, height: number): Plane {
  if (!known) return { x, z, height, slope: [0, 0] };
  const [dx, dz] = [x - known.x, z - known.z];
  const away = dx * dx + dz * dz;
  if (away < 0.1) return known;
  const share = (0.5 * (height - heightAt(known, [x, 0, z]))) / away;
  const turned = (rise: number, along: number) => clamp(rise + share * along, -STEEPEST, STEEPEST);
  return { x, z, height, slope: [turned(known.slope[0], dx), turned(known.slope[1], dz)] };
}

type Body = {
  position: Vec3;
  /** In world axes, and in those of the body, as the rates. */
  velocity: Vec3;
  through: Vec3;
  rates: Vec3;
  axes: { right: Vec3; up: Vec3; forward: Vec3 };
  /** At present, with what is in the tanks. */
  mass: number;
  inertia: Vec3;
};

/**
 * Adds up what water and land do to each patch of a hull: buoyancy, the lift of a planing bottom, the
 * grip of the keel, and drag. All that resists motion is taken at the end of the step, so that not
 * even the hardest landing can throw the hull back faster than it came.
 */
export function hullLoads(
  hull: Hull,
  dryMass: number,
  { position, velocity, through, rates, axes, mass, inertia }: Body,
  sea: Plane,
  land: Plane | undefined,
  dt: number,
) {
  const force: Vec3 = [0, 0, 0];
  const moment: Vec3 = [0, 0, 0];
  const { right, up, forward } = axes;
  const toBody = (v: Vec3): Vec3 => [vec3.dot(v, right), vec3.dot(v, up), -vec3.dot(v, forward)];
  const seen = (plane: Plane) => ({
    above: heightAt(plane, position) - position[1],
    /** Points out of the surface. */
    normal: toBody([-plane.slope[0], 1, -plane.slope[1]]),
  });
  const water = seen(sea);
  const ground = land && seen(land);
  const depthOf = ({ above, normal }: ReturnType<typeof seen>, at: Vec3) =>
    above - vec3.dot(at, normal);
  // Averages of the shape make up for what the patches lack or have too much of.
  const lift = dryMass / hull.volume;
  const speed = vec3.length(through);
  let volume = 0;
  let aground = 0;

  for (const { at, normal, area, chine, length } of hull.patches) {
    const [x, y, z] = at;
    const push = (f: Vec3) => {
      for (const axis of [0, 1, 2] as const) {
        force[axis] += f[axis];
        moment[axis] += vec3.cross(at, f)[axis];
      }
    };
    const depth = depthOf(water, at);
    const buried = ground ? depthOf(ground, at) : 0;
    if (depth <= 0 && buried <= 0) continue;

    const moving = vec3.add(through, vec3.cross(rates, at));
    // What the hull weighs at this place, shared among the patches that touch at a time.
    const inert = 1 / (1 / mass + (z * z) / inertia[0] + (x * x) / inertia[2]) / 4;
    const inertSideways = 1 / (1 / mass + (z * z) / inertia[1] + (y * y) / inertia[2]) / 4;
    const resist = (strength: number, inertness: number) =>
      strength / (1 + (strength * dt) / inertness);

    if (depth > 0) {
      const wetted = area * Math.min(depth / chine, 1);
      const pushed = area * displaced(Math.min(depth, 3.4 * (hull.waterline - hull.keel)), chine);
      volume += pushed;
      push(vec3.scale(water.normal, lift * pushed * GRAVITY));

      const entering = -vec3.dot(moving, normal);
      const planing = entering > 0 ? 0.5 * PLANING * speed : 0;
      push(vec3.scale(normal, resist(WATER * wetted * (planing + RADIATION), inert) * entering));

      const keel = 0.5 * WATER * GRIP * length * Math.min(depth, 2 * chine) * (speed + 0.5);
      const grip = -resist(keel, inertSideways) * moving[0];
      push([grip, 0, 0]);
      // The sides of the hull push back higher up than its bottom, so it heels less.
      moment[2] += grip * y * 0.7;
      const skin = 0.5 * WATER * FRICTION * wetted * speed;
      push([0, 0, -resist(skin, inert) * moving[2]]);
    }
    if (ground && buried > 0) {
      aground = Math.max(aground, buried);
      const sinking = -vec3.dot(moving, ground.normal);
      const stiff = (mass * GRAVITY) / 4 / SAND;
      const pressure = Math.max(stiff * (Math.min(buried, 0.6) + sinking * SAND * 2), 0);
      push(vec3.scale(ground.normal, Math.min(pressure, mass * 8 * GRAVITY)));
      const sliding = vec3.addScaled(moving, ground.normal, sinking);
      const pace = vec3.length(sliding);
      const rough = (pressure * (SLIDING.still + SLIDING.moving * pace)) / (pace + 0.2);
      push(vec3.scale(sliding, -resist(rough, Math.min(inert, inertSideways))));
    }
  }
  // Depth grows with the root of the volume, as a V-shaped hull gets wider.
  const immersion = Math.sqrt(volume / hull.volume);
  // A slow hull drags its own waves along, until it is fast enough to climb over them. Spray takes over then.
  const along = Math.hypot(velocity[0], velocity[2]);
  const pace = along / (0.85 * Math.sqrt(GRAVITY * (hull.stern - hull.bow)));
  const hump = (2 * pace * pace) / (1 + pace ** 4) + 0.15 * Math.min(pace, 1);
  const waves = HUMP * hump * Math.min(immersion ** 2, 2);
  const spray = SPRAY * Math.min(pace, 1) * Math.min(immersion * 5, 1);
  if (along > 0.01) {
    const drag = (dryMass * GRAVITY * (waves + spray)) / along;
    const [bx, by, bz] = toBody([velocity[0], 0, velocity[2]]);
    force[0] -= drag * bx;
    force[1] -= drag * by;
    force[2] -= drag * bz;
  }
  return { force, moment, immersion, closing: -vec3.dot(through, water.normal), aground };
}
