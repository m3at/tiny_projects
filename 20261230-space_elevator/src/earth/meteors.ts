import { Uniform } from '../gpu/layout.ts';
import type { Resources } from '../gpu/pass.ts';
import { add, addScaled, cross, dot, length, normalize, scale, type Vec3 } from '../linear/vec3.ts';
import { lerp } from '../math.ts';
import { EARTH_RADIUS } from '../sim/earth.ts';
import { SITE_LONGITUDE } from '../sim/sky.ts';
import type { World } from '../world.ts';

type Position = [longitude: number, latitude: number, height: number];
type Meteor = { begin: Vec3; end: Vec3; radiance: number; lasts: number; began: number };

/** The one of the film: when, in days, and where, over the sea east of Sri Lanka, in degrees and metres. */
export const FILMED = {
  days: 0.954,
  begin: [84.5, 5.1, 110e3] as Position,
  end: [82.3, 3.5, 82e3] as Position,
};
/** Seconds that it burns. Days pass quickly then, so it is faster than any real one. */
const FILMED_LASTS = 0.8;
/** Seconds after which nothing is left of a train. */
const FADED = 2.5;
/** Seconds between others, at least and at most. */
const PAUSES = [50, 160] as const;
/** Metres. From higher up, none would show. */
const HIGHEST = 6e6;

const RAD = Math.PI / 180;

/** In the site frame. */
export function placeOf([longitude, latitude, height]: Position): Vec3 {
  const [l, p, r] = [(longitude - SITE_LONGITUDE) * RAD, latitude * RAD, EARTH_RADIUS + height];
  return [
    r * Math.cos(p) * Math.sin(l),
    r * Math.cos(p) * Math.cos(l) - EARTH_RADIUS,
    -r * Math.sin(p),
  ];
}

/** Shooting stars: one that the film has at its moment, and rare faint ones for those who look around at night. */
export class Meteors {
  readonly resources: Resources;
  readonly #uniform: Uniform;
  #now?: Meteor;
  #days = Number.NaN;
  /** On the clock of the world. */
  #next = Number.NaN;

  constructor(device: GPUDevice, source: string) {
    this.#uniform = new Uniform(device, source, 'Meteor');
    this.resources = { meteor: this.#uniform.binding };
  }

  update(world: World) {
    const { days, time, cut, view } = world;
    const passed = days - this.#days;
    // Once begun it runs on the clock of the world, or it would hang in the sky while the film is paused.
    if (!cut && this.#days < FILMED.days && days >= FILMED.days && passed < 1e-3) {
      const [begin, end] = [placeOf(FILMED.begin), placeOf(FILMED.end)];
      this.#now = { begin, end, radiance: 2.4e-4, lasts: FILMED_LASTS, began: time };
    } else if (passed !== 0 || Number.isNaN(this.#next)) {
      // While days pass, as in the film, there is but the one. They stand still for visitors, and in a pause.
      this.#next = time + lerp(...PAUSES, Math.random());
    } else if (time > this.#next) {
      this.#next = time + lerp(...PAUSES, Math.random());
      this.#now = strewn(world);
    }
    if (cut || time - (this.#now?.began ?? time) > FADED) this.#now = undefined;
    this.#days = days;

    const m = this.#now;
    if (!m) {
      this.#uniform.set({ radiance: 0 });
      return;
    }
    const near = (p: Vec3) => scale(addScaled(p, view.eye, -1), 1e-3);
    const { radiance, lasts, began } = m;
    this.#uniform.set({
      begin: near(m.begin),
      end: near(m.end),
      radiance,
      lasts,
      age: time - began,
    });
  }
}

/** A faint one somewhere in view, if there is night. */
function strewn({ view, sun, time }: World): Meteor | undefined {
  const random = () => Math.random() * 2 - 1;
  const dir = normalize(add(view.forward, scale([random(), random(), random()], 0.4)));
  const eye = add(view.eye, [0, EARTH_RADIUS, 0]);
  if (length(eye) > EARTH_RADIUS + HIGHEST) return;
  // Where that direction meets the height at which they burn: from above on the near side, from below on the far one.
  const along = dot(eye, dir);
  const shell = along ** 2 - dot(eye, eye) + (EARTH_RADIUS + 95e3) ** 2;
  if (shell < 0) return;
  const inside = dot(eye, eye) < (EARTH_RADIUS + 95e3) ** 2;
  const distance = -along + (inside ? 1 : -1) * Math.sqrt(shell);
  if (distance <= 0) return;
  const middle = addScaled(eye, dir, distance);
  const up = normalize(middle);
  // Below the horizon there is only ground in that direction.
  if ((inside && dot(up, dir) < 0.05) || dot(up, sun) > -0.17) return;
  const heading = normalize(cross(up, [random(), random(), random()]));
  const lasts = lerp(0.4, 1.1, Math.random());
  // At 45 km/s, and down at a slant.
  const half = addScaled(scale(heading, 22e3 * lasts), up, -8e3 * lasts);
  const from = add(middle, [0, -EARTH_RADIUS, 0]);
  return {
    begin: addScaled(from, half, -1),
    end: add(from, half),
    radiance: lerp(2e-5, 7e-5, Math.random() ** 3),
    lasts,
    began: time,
  };
}
