import { fromAttitude, type Quat } from '../linear/quat.ts';
import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { clamp, smoothstep } from '../math.ts';
import { GRAVITY } from '../sim/control.ts';
import { type Voyage, voyageAt } from './motion.ts';
import { type Color, type Prop, randomness } from './settlement.ts';

const TAU = 2 * Math.PI;

/** What animals are shown with. Positions are in world coordinates, with y above the sea. */
export type Stage = {
  show(prop: Prop, turn: Quat, phase: number): void;
  /** Spray in the air: `cover` is the share of the light that it holds back. */
  puff(at: Vec3, radius: number, cover: number): void;
};

/** Birds that circle over one place, or over a boat. */
export type Flock = {
  id: string;
  kind: 'gulls' | 'frigates';
  /** World position, with y above the sea. */
  centre: Vec3;
  count: number;
  /** Metres from the centre to the widest circles. */
  spread: number;
};

/** Dark shapes that glide below the surface of clear and shallow water. */
export type Shoal = { x: number; z: number; count: number };

const WHITE: Color = [0.72, 0.73, 0.74];
const BLACK: Color = [0.012, 0.012, 0.014];
const GREY: Color = [0.055, 0.065, 0.08];

const animal = (model: Prop['model'], [x, y, z]: Vec3, more: Partial<Prop> = {}): Prop => ({
  model,
  x,
  y,
  z,
  scale: 1,
  tint: WHITE,
  accent: BLACK,
  random: 0,
  ...more,
});

/** Turn that somebody has who moves along a path and leans into its bends, from three points on it. */
function along([a, b, c]: [Vec3, Vec3, Vec3], step: number): Quat {
  const [vx, vy, vz] = vec3.scale(vec3.subtract(c, a), 1 / (2 * step));
  const [ax, , az] = vec3.scale(vec3.addScaled(vec3.add(a, c), b, -2), 1 / step ** 2);
  const heading = Math.atan2(vx, -vz);
  const sideways = ax * Math.cos(heading) + az * Math.sin(heading);
  return fromAttitude(
    heading,
    Math.atan2(vy, Math.hypot(vx, vz)),
    -clamp(Math.atan(sideways / GRAVITY), -1.2, 1.2),
  );
}

/** The wing beat as world.wgsl unpacks it: a phase in [0, 2 pi) and an amplitude in [0, 1]. */
const beat = (phase: number, amplitude: number) =>
  Math.round(amplitude * 15) * 8 + (((phase % TAU) + TAU) % TAU);

/** How frightened a flock is, from 0 to 1, and of what: where the aircraft was headed, and from where. */
type Alarm = { level: number; forward: Vec3; away: Vec3 };

/** A number of its own for every name. */
const seedOf = (id: string) =>
  [...id].reduce((sum, letter) => (sum * 31 + letter.charCodeAt(0)) % 4096, 7);

export class Wildlife {
  readonly #alarms = new Map<string, Alarm>();

  /**
   * `aircraft` is a world position, `velocity` in m/s. `drift` is the velocity of the centre of the
   * flock.
   */
  fly(
    flock: Flock,
    stage: Stage,
    aircraft: Vec3,
    velocity: Vec3,
    time: number,
    seconds: number,
    drift: Vec3 = [0, 0, 0],
  ) {
    const { centre, count, spread, kind } = flock;
    const frigates = kind === 'frigates';
    const offset = vec3.subtract(centre, aircraft);
    const pace = vec3.length(velocity);
    // They take to flight a moment before the aircraft arrives, and calm down slowly.
    const seen = spread + 2.2 * Math.max(pace, 40);
    const near = vec3.length(offset) < seen;
    const before = this.#alarms.get(flock.id);
    // Where to is decided once, or they would turn with the aircraft.
    const { forward, away } = before?.level
      ? before
      : { forward: vec3.scale(velocity, 1 / Math.max(pace, 1)), away: offset };
    const calm = before?.level ?? 0;
    const alarm = clamp(calm + seconds * (near ? 0.25 : -0.07), 0, 1);
    if (alarm) this.#alarms.set(flock.id, { level: alarm, forward, away });
    else this.#alarms.delete(flock.id);
    const rate = seconds > 0 ? (alarm - calm) / seconds : 0;

    const random = randomness(count, seedOf(flock.id), 71);
    const around = random.next() < 0.5 ? -1 : 1;
    for (let i = 0; i < count; i++) {
      const phase = random.between(0, TAU);
      const radius = spread * random.between(0.25, 1);
      const speed = random.between(9, 12);
      const height = random.between(-0.35, 0.35) * spread * (frigates ? 1.6 : 0.8);
      const reach = random.between(18, 42);
      // Some are startled earlier than others.
      const nerve = random.between(0, 0.35);
      const [rx, ry, rz] = [
        random.between(-1, 1),
        random.between(-0.5, 0.9),
        random.between(-1, 1),
      ];
      // Off the flight path, to whichever side is closer.
      const side = Math.sign(away[0] * -forward[2] + away[2] * forward[0] + 40 * rx) || 1;
      const flee: Vec3 = [rx - side * forward[2], ry, rz + side * forward[0]];
      const at = (t: number): Vec3 => {
        const angle = phase + (around * speed * t) / radius;
        const fled = smoothstep(nerve, nerve + 0.65, alarm + rate * (t - time)) * reach;
        const [wx, wz] = [Math.sin(t * 0.13 + phase * 2), Math.sin(t * 0.1 + phase * 3)];
        const loose = 0.35 * spread;
        return [
          centre[0] +
            drift[0] * (t - time) +
            Math.cos(angle) * radius +
            wx * loose +
            flee[0] * fled,
          Math.max(centre[1] + height + 0.1 * spread * Math.sin(t * 0.21 + phase), 2.5) +
            flee[1] * fled,
          centre[2] +
            drift[2] * (t - time) +
            Math.sin(angle) * radius +
            wz * loose +
            flee[2] * fled,
        ];
      };
      const step = 0.15;
      // Bursts of wing beats between glides.
      const effort = smoothstep(-0.2, 0.5, Math.sin(time * 0.7 + phase * 5));
      const amplitude = frigates ? 0.06 : 0.12 + 0.6 * Math.max(effort, smoothstep(0, 0.2, alarm));
      const flap = beat(time * TAU * (frigates ? 1.6 : 2.9) * random.between(0.9, 1.1), amplitude);
      const here = at(time);
      stage.show(
        animal(frigates ? 'frigatebird' : 'gull', here, {
          tint: frigates ? BLACK : WHITE,
          scale: random.between(1, 1.35),
          random: random.next(),
        }),
        along([at(time - step), here, at(time + step)], step),
        flap,
      );
    }
  }
}

/** Seconds from one deep dive of a whale to the next, and when it breathes and dives. */
const WHALE_CYCLE = 84;
const BREATHS = [6, 20, 34, 48];
const DIVE = 51;

/** Rises for a few breaths, then lifts its fluke and is gone for a while. */
export function whale(route: Voyage, stage: Stage, time: number) {
  const now = (((time + route.random * 1000) % WHALE_CYCLE) + WHALE_CYCLE) % WHALE_CYCLE;
  const { x, z, heading } = voyageAt(route, time);
  let y = -3.4 * route.scale;
  let pitch = 0;
  let bend = 0.12 * Math.sin(time * 0.9);
  for (const breath of BREATHS) {
    const t = (now - breath) / 3;
    const rise = Math.exp(-t * t);
    y += 2.5 * rise * route.scale;
    pitch -= 0.35 * t * rise;
    bend += 0.5 * smoothstep(-0.5, 1, t) * rise;
  }
  if (now > DIVE - 1.5) {
    const t = now - DIVE;
    // Over the hump first, then steeply down with the tail in the air.
    pitch -= 1.05 * smoothstep(-1.5, 4.5, t);
    bend += 0.9 * smoothstep(-1, 2, t) * (1 - smoothstep(3, 6, t));
    const back = smoothstep(WHALE_CYCLE - DIVE - 12, WHALE_CYCLE - DIVE, t);
    y += (1.4 * smoothstep(-1, 2.5, t) - 13 * smoothstep(3, 12, t)) * (1 - back) * route.scale;
    pitch *= 1 - back;
  }
  const body = animal('whale', [x, y, z], {
    scale: route.scale,
    tint: route.tint,
    accent: route.accent,
    random: route.random,
  });
  if (y > -9) stage.show(body, fromAttitude(heading, pitch, 0.05 * Math.sin(time * 0.4)), bend);
  stage.show(
    { ...body, model: 'shade', y: 0, scale: 14 * route.scale, random: 0 },
    fromAttitude(heading),
    y,
  );
  const [ahead, aside] = [Math.sin(heading), -Math.cos(heading)];
  const wash = smoothstep(-2.2, -1, y);
  if (wash > 0) {
    stage.show({ ...body, model: 'wake', y: 0, scale: 11 }, fromAttitude(heading), 2.6 * wash);
  }
  for (const breath of BREATHS) {
    const age = now - breath + 0.6;
    if (age < 0 || age > 5) continue;
    // Where the head was when it blew.
    const from = voyageAt(route, time - age);
    for (let i = 0; i < 4; i++) {
      const rise = 1 - Math.exp(-3 * age);
      stage.puff(
        [
          from.x + ahead * 4.6 + 1.1 * age,
          0.6 + (1.4 + 1.5 * i) * rise - 0.12 * age * age,
          from.z + aside * 4.6 + 0.3 * i * rise,
        ],
        (0.35 + 0.28 * i) * (0.4 + rise) + 0.35 * age,
        0.75 * smoothstep(0, 0.25, age) * (1 - smoothstep(1.2, 5, age)),
      );
    }
  }
}

/** Dolphins that take turns to leap ahead of a boat. */
export function dolphins(boat: Voyage, stage: Stage, time: number) {
  const random = randomness(Math.floor(boat.random * 4096), 0, 73);
  const { x, z, heading } = voyageAt(boat, time);
  const [fx, fz] = [Math.sin(heading), -Math.cos(heading)];
  const pace = 7;
  const kick = 6.6;
  for (let i = 0; i < 7; i++) {
    const period = random.between(4, 7);
    const t = (time + random.between(0, 100)) % period;
    const flight = (2 * kick) / GRAVITY;
    // It gains on the others in the air, and falls back below the water.
    const gain =
      t < flight ? 2.4 * (t / flight - 0.5) : 2.4 * (0.5 - (t - flight) / (period - flight));
    const forward = 9 + random.between(-9, 5) + gain;
    const sideways =
      (random.next() < 0.5 ? -1 : 1) * random.between(3, 8) + 0.8 * Math.sin(time * 0.4 + i * 2);
    const y = -0.75 + (t < flight ? kick * t - (GRAVITY / 2) * t * t : 0);
    const at: Vec3 = [x + fx * forward - fz * sideways, y, z + fz * forward + fx * sideways];
    const body = animal('dolphin', at, {
      scale: random.between(0.9, 1.1),
      tint: GREY,
      accent: [0.35, 0.36, 0.37],
      random: 0.3,
    });
    if (t < flight) {
      const slope = Math.atan2(kick - GRAVITY * t, pace);
      stage.show(body, fromAttitude(heading, slope), 0.25 * Math.sin(t * 5));
    } else {
      stage.show({ ...body, model: 'shade', y: 0, scale: 2.6 }, fromAttitude(heading), -1);
    }
    for (const splash of [0.12, flight - 0.1]) {
      const age = t - splash;
      if (age < 0 || age > 0.9) continue;
      const back = -pace * age;
      stage.puff(
        [at[0] + fx * back, 0.15 + 1.2 * age - 1.6 * age * age, at[2] + fz * back],
        0.25 + 0.8 * age,
        0.45 * (1 - age / 0.9),
      );
    }
  }
}

/** Rays that circle slowly over the sand. */
export function rays({ x, z, count }: Shoal, stage: Stage, time: number) {
  const random = randomness(Math.round(x), Math.round(z), 74);
  for (let i = 0; i < count; i++) {
    const radius = random.between(14, 40);
    const angle = random.between(0, TAU) + (time * 1.3) / radius;
    const [ox, oz] = [random.between(-35, 35), random.between(-35, 35)];
    const at: Vec3 = [x + ox + radius * Math.sin(angle), 0, z + oz - radius * Math.cos(angle)];
    const ray = animal('shade', at, { scale: random.between(3.5, 6), random: 1 });
    stage.show(ray, fromAttitude(angle + Math.PI / 2), -2.5);
  }
}
