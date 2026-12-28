/** The great storm, seen from the CPU: where it stands and what it does to an aircraft. */

import type { Vec3 } from '../linear/vec3.ts';
import { clamp, lerp, smoothstep } from '../math.ts';
import { hash22 } from './hash.ts';

/** Radii in metres of the wall around the eye and of the storm's outer wall. */
export const TEMPEST = { eye: 5600, wall: 23000 } as const;

/** How far ahead of the aircraft the wall stands when the weather is chosen, in metres. */
const APPROACH = 25000;
/** Distance in metres at which nothing of it can be seen any more. */
const LOST = 170000;
/** Seconds in which it condenses or dissolves. */
const FORMATION = 4;
/** Radians per second; mirrored in frame.wgsl. Seen from above, it turns against the clock, and angles grow with it. */
const SPIN = -0.0035;

type Place = [x: number, z: number];

/** What the air does at one point, with strengths in [0, 1]. */
export type Conditions = {
  wind: number;
  turbulence: number;
  /** In m/s, negative where the air sinks. */
  updraught: number;
  rain: number;
  hail: number;
};
/** Rain or hail that hangs beneath the storm; angles are those at which it began to turn. */
type Curtain = { angle: number; away: number; base: number; radius: number; rain: number };
const CURTAINS = [
  // Around the foot of the wall, and from the ceiling of the hall within it.
  ...Array.from(
    { length: 15 },
    (_, i) => ({ i, of: 15, away: [20000, 24500], base: 2700 }) as const,
  ),
  ...Array.from(
    { length: 16 },
    (_, i) => ({ i, of: 16, away: [11000, 17000], base: 3600 }) as const,
  ),
].map(({ i, of, away, base }): Curtain => {
  const [a, b, c, d] = hash22(i, of, 72);
  // Hail falls in few and narrow shafts, and hides more.
  const hail = d > 0.75;
  return {
    angle: ((i + 0.8 * a) / of) * 2 * Math.PI,
    away: lerp(away[0], away[1], b),
    base,
    radius: hail ? lerp(350, 600, c) : lerp(450, 1500, c),
    rain: hail ? 0.9 : lerp(0.3, 0.9, d / 0.75),
  };
});

/**
 * Waterspouts, by the angle they began at from the highest top, their distance to the centre, their
 * height, the radius of the rope, and how far the top is from being above the foot.
 */
export const SPOUTS = [
  { angle: 0.62, away: 23500, height: 3900, radius: 85, lean: 1500 },
  { angle: 1.13, away: 22300, height: 3500, radius: 120, lean: 900 },
  { angle: 2.7, away: 22800, height: 3600, radius: 90, lean: 1300 },
  { angle: 4.4, away: 23000, height: 3700, radius: 105, lean: 1100 },
  { angle: 5.6, away: 14500, height: 4200, radius: 100, lean: 700 },
];

const CALM: Conditions = { wind: 0, turbulence: 0, updraught: 0, rain: 0, hail: 0 };

/** Rises from 0 to 1 between the first two numbers and falls back between the others. */
const band = (x: number, [a, b, c, d]: readonly [number, number, number, number]) =>
  smoothstep(a, b, x) * (1 - smoothstep(c, d, x));

export class Tempest {
  /** In cloud space, so that it drifts with the clouds. */
  centre?: Place;
  /** How far it has turned, in radians. */
  turned = 0;
  /** From 0 to 1 as it condenses. */
  presence = 0;

  /** Stands the storm somewhere so that from `side`, an angle, its highest dome is in front and to the right. */
  place(centre: Place, side: number) {
    this.centre = centre;
    this.turned = side - 0.9;
  }

  /** Stands it on the way of an aircraft at a point in cloud space, unless there is one within sight. */
  placeAhead([x, z]: Place, heading: Vec3) {
    if (this.centre && Math.hypot(x - this.centre[0], z - this.centre[1]) < LOST) return;
    this.presence = 0;
    const [dx = 0, , dz = 0] = heading;
    const length = Math.hypot(dx, dz) || 1;
    const away = APPROACH + TEMPEST.wall;
    this.place([x + (dx / length) * away, z + (dz / length) * away], Math.atan2(-dz, -dx));
  }

  /** Condenses as long as it is `wanted`, and dissolves when it no longer is; at once with `flush`. */
  advance(dt: number, wanted: boolean, flush: boolean) {
    const change = flush ? 1 : dt / FORMATION;
    this.presence = clamp(this.presence + (wanted ? change : -change));
    this.turned = (this.turned + SPIN * dt) % (2 * Math.PI);
  }

  /** Where it is, once there is enough of it for lightning. */
  get grown() {
    return this.presence > 0.7 ? this.centre : undefined;
  }

  /** Its rain, as the shafts below other clouds. */
  get curtains() {
    const { centre, turned, presence } = this;
    if (!centre) return [];
    return CURTAINS.map(({ angle, away, base, radius, rain }) => ({
      x: centre[0] + Math.cos(angle + turned) * away,
      z: centre[1] + Math.sin(angle + turned) * away,
      base,
      radius,
      rain: rain * presence,
    }));
  }

  /** Where its waterspouts stand, in cloud space. */
  get spouts() {
    const { centre, turned, presence } = this;
    if (!centre) return [];
    return SPOUTS.map(({ angle, away, height, radius, lean }) => {
      const [x, z] = [Math.cos(angle + turned), Math.sin(angle + turned)];
      return {
        foot: [centre[0] + x * away, centre[1] + z * away] as Place,
        // The top runs ahead of the foot, and is drawn inwards.
        lean: [lean * (0.8 * z - 0.6 * x), lean * (-0.8 * x - 0.6 * z)] as Place,
        height,
        radius,
        strength: presence,
        phase: angle,
      };
    });
  }

  /**
   * At a point in cloud space, `altitude` metres above the sea. The storm of tempest_bake.wgsl in broad
   * strokes: from the outside in there are its wall, a hall where the air sinks, and the wall of the eye.
   */
  conditions([x, z]: Place, altitude: number): Conditions {
    if (!this.centre || !this.presence) return CALM;
    const radius = Math.hypot(x - this.centre[0], z - this.centre[1]);
    // The eye widens upwards.
    const lean = 1.05 * Math.max(altitude - 900, 0);
    const outer = band(radius, [18000, 20500, 24000, 27500]);
    const inner = band(radius, [TEMPEST.eye + lean - 900, TEMPEST.eye + lean + 500, 9500, 11000]);
    const hall = band(radius, [9000, 11000, 18000, 20500]);
    const low = this.presence * (1 - smoothstep(6000, 11000, altitude));
    const top = this.presence * (1 - smoothstep(14000, 18000, altitude));
    const wall = Math.max(outer, inner);
    const above = smoothstep(200, 1500, altitude);
    const spout = this.presence * this.#nearSpout([x, z], altitude);
    return {
      wind: low * band(radius, [4000 + lean, 6500 + lean, 24000, 48000]),
      turbulence: Math.max(spout, top * Math.max(wall * (0.45 + 0.55 * above), 0.5 * hall * low)),
      updraught: above * (top * (24 * outer + 15 * inner) - 9 * hall * low) + 30 * spout,
      rain: low * Math.max(0.85 * wall, hall),
      hail: this.presence * wall * band(altitude, [1500, 3000, 8000, 11000]),
    };
  }

  /** From 0 to 1 within a waterspout, and in the air that whirls around it. */
  #nearSpout([x, z]: Place, altitude: number) {
    return Math.max(
      0,
      ...this.spouts.map(({ foot, lean, height, radius }) => {
        const rise = Math.min(altitude / height, 1) ** 2;
        const away = Math.hypot(x - foot[0] - lean[0] * rise, z - foot[1] - lean[1] * rise);
        return (
          (1 - smoothstep(1.5, 5, away / radius)) * (1 - smoothstep(0.8, 1.1, altitude / height))
        );
      }),
    );
  }

  /** How much of the sky it hides at sea level, as in frame.wgsl. */
  gloom([x, z]: Place) {
    if (!this.centre) return 0;
    const radius = Math.hypot(x - this.centre[0], z - this.centre[1]);
    return this.presence * smoothstep(4800, 7500, radius) * (1 - smoothstep(32000, 62000, radius));
  }

  /** Exposure that makes up for some of the light it takes, on a day or a `night` from 0 to 1. */
  dilation(place: Place, altitude: number, night: number) {
    const below = 1 - smoothstep(8000, 12000, altitude);
    return 1 + 2 * night * below * this.gloom(place) + 0.8 * this.conditions(place, altitude).hail;
  }

  /** For `frame.tempest`, seen from a point in cloud space. Out of reach of everything without a storm. */
  uniform([x, z]: Place): [number, number, number, number] {
    const { centre } = this;
    return centre ? [centre[0] - x, centre[1] - z, this.turned, this.presence] : [1e8, 1e8, 0, 0];
  }
}
