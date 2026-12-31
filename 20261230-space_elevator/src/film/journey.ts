import { add, cross, normalize, scale, type Vec3 } from '../linear/vec3.ts';
import { clamp, smoothstep } from '../math.ts';
import { DECK, PETALS_OPEN, speedAt, sunlit } from '../sim/climb.ts';
import { EARTH_RADIUS, GEO_ALTITUDE, weight } from '../sim/earth.ts';
import { Pendulum } from '../sim/pendulum.ts';
import { sunAndMoon } from '../sim/sky.ts';
import type { View, World } from '../world.ts';
import { type Picture, pictureAt, startOf } from './film.ts';
import { FreeCamera, type Steering } from './free.ts';
import { sway } from './lens.ts';
import { LENGTH, SHOTS } from './shots.ts';

const RAD = Math.PI / 180;
/** All climbers go up, as they cannot pass each other. One with cargo is ahead, already beyond the station. */
const FREIGHT = GEO_ALTITUDE + 1700;
/** Seconds after which the camera of the film turns back to where it was meant to look. */
const PATIENCE = 2.5;
/** Seconds before a cut at which work for the next scene may begin. */
const NOTICE = 3;
/** Whether the visitor asked for as little motion as possible. The film moves slowly anyway, but its camera can be steady. */
const STILL = globalThis.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
/** Metres from the climber beyond which there is nothing to see around the free camera. */
const FAR = 5e3;
/** Within this distance of the ribbon and of the floor, the camera is in the cabin. */
const CABIN = { away: 5.6, low: 0, high: 3 };

/** Turned by degrees to the right and up. */
function turned(view: View, right: number, up: number): View {
  const side = normalize(cross(view.forward, view.up));
  const [a, b] = [right * RAD, up * RAD];
  const forward = normalize(
    add(
      add(scale(view.forward, Math.cos(a) * Math.cos(b)), scale(side, Math.sin(a) * Math.cos(b))),
      scale(view.up, Math.sin(b)),
    ),
  );
  return { ...view, forward };
}

/** How far the petals are open: above the air, and as long as the sun shines on them. */
export function petalsAt(days: number, climber: number, hours = 0.15) {
  const height = smoothstep(PETALS_OPEN, PETALS_OPEN * 1.9, climber);
  if (height === 0) return 0;
  // They fold around sunset, so sample whether the sun shines a little before and after.
  const span = hours / 24;
  let light = 0;
  for (let i = 0; i < 9; i++) light += sunlit(days + ((i - 4) / 4) * span, climber) ? 1 / 9 : 0;
  return height * smoothstep(0, 1, light);
}

/** The journey, as the film tells it or as the visitor wants it. */
export class Journey {
  mode: 'film' | 'free' = 'film';
  /** Seconds of the film. */
  time = 0;
  playing = false;
  readonly free = new FreeCamera();
  readonly #pendulum = new Pendulum();
  /** Called when the pendulum passes its lowest point. */
  onSwing: () => void = () => {};
  /** What the visitor adds to the view of the film: degrees to the right and up, and magnification. */
  #aside = { right: 0, up: 0, zoom: 1, idle: 0 };
  #clock = 0;
  #cut = true;
  /** Seconds since the last cut. They pass while the film is paused as well, so that a dissolve always ends. */
  #shownFor = 0;
  #shown = -1;
  #lit = { key: '', value: 0 };
  /** Called right before a picture that does not continue the one before. */
  onCut: () => void = () => {};

  get ended() {
    return this.time >= LENGTH;
  }

  jump(time: number) {
    this.time = clamp(time, 0, LENGTH);
    this.#cut = true;
  }

  /** Leaves the film where it is. */
  escape() {
    if (this.mode === 'free') return;
    const { days, climber } = this.picture();
    this.free.leave(this.#filmView(), climber, days);
    this.mode = 'free';
    // From the boat of the first scene, it would be a long way to anywhere.
    if (Math.hypot(...this.free.offset) > FAR) this.visit(1);
  }

  /** Goes to one of the `PLACES` next to the climber, and leaves the film for it. */
  visit(index: number) {
    this.escape();
    this.free.visit(index);
    this.#cut = true;
  }

  rejoin() {
    if (this.mode === 'film') return;
    this.mode = 'film';
    this.#aside = { right: 0, up: 0, zoom: 1, idle: 0 };
    this.#cut = true;
  }

  /** For whatever moves the free camera at once. */
  cut() {
    this.#cut = true;
  }

  picture(): Picture {
    return pictureAt(this.time);
  }

  turn(right: number, up: number) {
    if (this.mode === 'free') this.free.turn(right, up);
    else {
      const a = this.#aside;
      a.right += right;
      a.up = clamp(a.up + up, -80, 80);
      a.idle = 0;
    }
  }

  magnify(factor: number) {
    if (this.mode === 'free') this.free.fov = clamp(this.free.fov / factor, 8, 90);
    else {
      this.#aside.zoom = clamp(this.#aside.zoom * factor, 0.6, 5);
      this.#aside.idle = 0;
    }
  }

  #filmView() {
    const { view } = this.picture();
    const { right, up, zoom } = this.#aside;
    const own = turned(sway(view, this.#clock, STILL ? 0 : 0.18), right, up);
    return { ...own, fov: 2 * Math.atan(Math.tan(own.fov / 2) / zoom) };
  }

  /** The world after another `dt` seconds. */
  advance(dt: number, steering: Steering, holding: boolean): World & { picture?: Picture } {
    this.#clock += dt;
    if (this.mode === 'free') return this.#world(dt, this.#freeState(dt, steering));

    if (this.playing) this.time = Math.min(this.time + dt, LENGTH);
    const a = this.#aside;
    if (!holding) a.idle += dt;
    if (a.idle > PATIENCE) {
      const share = Math.exp(-dt / 0.9);
      a.right *= share;
      a.up *= share;
      a.zoom **= share;
    }
    const picture = this.picture();
    if (picture.index !== this.#shown) this.#cut = true;
    this.#shown = picture.index;
    const { shot, days, climber } = picture;
    this.#shownFor = this.#cut ? 0 : this.#shownFor + dt;
    const shown = this.#shownFor;
    const held = shot.dissolve ? 1 - smoothstep(0, shot.dissolve, shown) : 0;
    const world = this.#world(
      dt,
      {
        view: this.#filmView(),
        days,
        climber,
        lamps: shot.lamps ?? 1,
        inside: shot.inside ?? false,
      },
      shot.petalHours,
    );
    const left = shot.seconds - picture.since;
    const next = SHOTS[picture.index + 1];
    // While paused as well, or what is prepared by then would be thrown away.
    const soon = next && left < NOTICE ? pictureAt(startOf(picture.index + 1)).days : undefined;
    return { ...world, soon, picture: { ...picture, held, shown } };
  }

  #freeState(dt: number, steering: Steering) {
    const { free } = this;
    free.update(dt, steering);
    const [x, y, z] = free.offset;
    const inside = Math.hypot(x, z) < CABIN.away && y > CABIN.low && y < CABIN.high;
    return { view: free.view(), days: free.days, climber: free.climber, lamps: 1, inside };
  }

  #world(
    dt: number,
    state: Pick<World, 'view' | 'days' | 'climber' | 'lamps' | 'inside'>,
    petalHours?: number,
  ): World {
    const { days, climber, view } = state;
    const { eye } = view;
    const cut = this.#cut;
    if (cut) this.onCut();
    this.#cut = false;
    const { sun, moon } = sunAndMoon(days, [eye[0], eye[1] + EARTH_RADIUS, eye[2]] as Vec3);
    const felt = weight(climber);
    if (this.#pendulum.advance(dt, felt)) this.onSwing();
    const key = `${days.toFixed(4)} ${climber.toPrecision(4)} ${petalHours}`;
    if (key !== this.#lit.key) this.#lit = { key, value: petalsAt(days, climber, petalHours) };
    return {
      ...state,
      cut,
      time: this.#clock,
      dt,
      sun,
      moon,
      climbSpeed: climber > DECK + 0.01 && climber < GEO_ALTITUDE - 10 ? speedAt(days) : 0,
      petals: this.#lit.value,
      freight: FREIGHT,
      weight: felt,
      swing: this.#pendulum.angle,
    };
  }
}
