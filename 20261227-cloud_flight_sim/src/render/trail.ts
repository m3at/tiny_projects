import type { Resources } from '../gpu/pass.ts';
import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { clamp, smoothstep } from '../math.ts';

/** Length of the array in trail.wgsl. */
export const TRAIL_POINTS = 128;
const FLOATS = 20;
/** A new point is left after this many metres, or sooner when the path bends or the aircraft is slow. */
const SPACING = 90;
const INTERVAL = 0.5;
/** The same while the hull is in the water, as its spray shows how deep it was at every moment. */
const WET_INTERVAL = 0.2;
const CLOSEST = 2;
/** Seconds within which most of the water has run off a hull. */
const DRAINING = 1.8;
const BEND = 0.06;
/** Longest stretch between two points, one long frame at full speed included. */
export const TRAIL_STRIDE = SPACING + 50;
/** Pieces that each stretch of a contrail is bent into. */
export const TRAIL_PIECES = 6;
/** Seconds after which points are forgotten. */
const LIFETIME = 60;

type TrailPoint = {
  /** World position in metres. */
  position: Vec3;
  right: Vec3;
  load: number;
  speed: number;
  afterburner: number;
  jet: boolean;
  /** Where the right wingtip is: metres to the right and up. */
  tip: readonly [number, number];
  /** How deep the hull is in the water, and how fast the tanks are being emptied, both from 0 to 1. */
  immersion: number;
  pour: number;
  /** Speed at which it met the water, fading, in m/s. */
  impact: number;
  /** Whether probes scoop up water, from 0 to 1. */
  scoop: number;
};
type Mark = TrailPoint & {
  time: number;
  travelled: number;
  /** How much water still runs off the hull. */
  drip: number;
};

/** Sizes of the arrays in cloud_wake.wgsl. The path has one more point, ahead of the aircraft. */
export const WAKE = { points: TRAIL_POINTS + 1, runs: 16, run: TRAIL_POINTS / 16 } as const;
/** Seconds until the clouds have closed again, and how far from the path they are stirred. */
export const WAKE_LIFE = 20;
export const WAKE_REACH = 72;

/** Nothing stirs the water from higher up than this, in metres. */
export const WASH_ALTITUDE = 60;
const PUFF_SPACING = 8.5;
/** Spray over water: how long it lasts, and the puffs that cover a stretch of the trail. */
export const SPRAY = {
  seconds: 6,
  spacing: PUFF_SPACING,
  puffs: Math.ceil(TRAIL_STRIDE / PUFF_SPACING),
} as const;

/** Whether the hull met or left the water between two moments, or the tanks opened or closed. */
const changes = (a: TrailPoint, b: TrailPoint) =>
  a.immersion > 0 !== b.immersion > 0 || a.pour > 0 !== b.pour > 0;

/** Remembers the aircraft's recent path for everything it leaves behind. */
export class Trail {
  readonly views: Resources;
  readonly #device: GPUDevice;
  readonly #buffer: GPUBuffer;
  readonly #data = new Float32Array(TRAIL_POINTS * FLOATS);
  readonly #wakeBuffer: GPUBuffer;
  readonly #wake = new Float32Array((WAKE.points + WAKE.runs) * 4);
  /** Newest first. The first one follows the aircraft until it is far enough from the second. */
  #marks: Mark[] = [];
  #time = 0;
  #start = 0;
  /** From the aircraft to where the clouds begin to part. */
  #ahead: Vec3 = [0, 0, 0];

  constructor(device: GPUDevice) {
    this.#device = device;
    const storage = (size: number) =>
      device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.#buffer = storage(this.#data.byteLength);
    this.#wakeBuffer = storage(this.#wake.byteLength);
    this.views = { trail: { buffer: this.#buffer }, wake: { buffer: this.#wakeBuffer } };
  }

  /** Of the aircraft at present, in m/s. */
  get speed() {
    return this.#marks[0]?.speed ?? 0;
  }

  /** How much spray reaches the windscreen, from 0 to 1: while a hull ploughs, and when it lands hard. */
  get splashing() {
    const { immersion = 0, speed = 0, impact = 0 } = this.#marks[0] ?? {};
    if (immersion <= 0) return 0;
    const ploughing = smoothstep(0.3, 0.8, immersion) * smoothstep(4, 11, speed);
    return Math.min(0.5 * ploughing + 0.3 * impact, 1);
  }

  /** Seconds since something was last true of the aircraft. */
  since(state: (mark: Mark) => boolean) {
    return this.#time - (this.#marks.find(state)?.time ?? Number.NEGATIVE_INFINITY);
  }

  /** Forgets the path, for use after teleporting the aircraft, and counts the metres flown from `travelled`. */
  clear(travelled = 0) {
    this.#marks = [];
    this.#start = travelled;
  }

  /** Moves the aircraft on by `dt` seconds. */
  advance(point: TrailPoint, dt: number) {
    this.#time += dt;
    const [head, last, before] = this.#marks;
    const moved: Vec3 = head ? step(point, head) : [0, 0, 0];
    const distance = vec3.length(moved);
    const lead = distance > 0 ? (30 + 0.15 * point.speed) / distance : 0;
    this.#ahead = vec3.scale(moved, lead);
    const mark: Mark = {
      ...point,
      position: [...point.position],
      time: this.#time,
      travelled: (head?.travelled ?? this.#start) + distance,
      drip: Math.max(point.immersion, (head?.drip ?? 0) * Math.exp(-dt / DRAINING)),
    };
    const spacing = clamp(
      point.speed * (point.immersion > 0 ? WET_INTERVAL : INTERVAL),
      CLOSEST,
      SPACING,
    );
    // Such a moment is kept, and so is the one after it.
    const lasting = head && last && (changes(mark, head) || changes(head, last));
    const far = head && last && length(head, last) > (lasting ? CLOSEST : spacing);
    if (head && last && !far && bend(head, last, before) <= BEND) {
      this.#marks[0] = mark;
    } else {
      this.#marks.unshift(mark);
    }
    while (
      this.#marks.length > TRAIL_POINTS ||
      this.#time - (this.#marks.at(-1)?.time ?? this.#time) > LIFETIME
    ) {
      this.#marks.pop();
    }
  }

  /** Writes the trail relative to the camera, given the wind velocity. */
  upload(camera: Vec3, wind: [number, number]) {
    const oldest = this.#marks.at(-1);
    if (!oldest) return;
    this.#uploadWake(camera, wind);
    const [x, y, z] = camera;
    for (let i = 0; i < TRAIL_POINTS; i++) {
      const {
        position,
        right,
        time,
        load,
        speed,
        afterburner,
        travelled,
        jet,
        tip,
        immersion,
        pour,
        impact,
        scoop,
        drip,
      } = this.#marks[i] ?? oldest;
      const [px, py, pz] = position;
      const age = this.#time - time;
      this.#data.set(
        [
          ...[px - x, py - y, pz - z, age, ...right, load],
          ...[speed, afterburner, travelled, jet ? 1 : 0, ...tip, immersion, pour],
          ...[impact, scoop, drip],
        ],
        i * FLOATS,
      );
    }
    this.#device.queue.writeBuffer(this.#buffer, 0, this.#data);
  }

  #uploadWake([x, y, z]: Vec3, wind: [number, number]) {
    const path = this.#marks.map(({ position: [px, py, pz], time }) => {
      const age = this.#time - time;
      return [px + wind[0] * age - x, py - y, pz + wind[1] * age - z, age];
    });
    const [head = [0, 0, 0, 0]] = path;
    path.unshift([...this.#ahead.map((v, i) => v + (head[i] ?? 0)), -1]);
    this.#wake.fill(0);
    for (let i = 0; i < WAKE.points; i++) {
      this.#wake.set(path[i] ?? (path.at(-1) as number[]), i * 4);
    }
    for (let i = 0; i < WAKE.runs; i++) {
      const run = path.slice(i * WAKE.run, (i + 1) * WAKE.run + 1);
      if (run.length < 2 || (run[0]?.[3] ?? 0) > WAKE_LIFE) break;
      const middle = [0, 1, 2].map((axis) => {
        const values = run.map((p) => p[axis] ?? 0);
        return (Math.min(...values) + Math.max(...values)) / 2;
      });
      const radius = Math.max(
        ...run.map((p) => Math.hypot(...middle.map((v, axis) => v - (p[axis] ?? 0)))),
      );
      this.#wake.set([...middle, radius + WAKE_REACH], (WAKE.points + i) * 4);
    }
    this.#device.queue.writeBuffer(this.#wakeBuffer, 0, this.#wake);
  }
}

const step = (a: TrailPoint, b: TrailPoint) => vec3.subtract(a.position, b.position);
const length = (a: Mark, b: Mark) => vec3.length(step(a, b));

/** Angle in radians between the last two stretches. */
function bend(a: Mark, b: Mark, c: Mark | undefined): number {
  if (!c) return 0;
  const [u, v] = [step(a, b), step(b, c)];
  // Too short to tell the direction.
  if (vec3.length(u) < 4 || vec3.length(v) === 0) return 0;
  return vec3.angle(u, v);
}
