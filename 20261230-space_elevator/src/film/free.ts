import { add, addScaled, cross, normalize, scale, type Vec3 } from '../linear/vec3.ts';
import { clamp } from '../math.ts';
import { DECK, dayAt } from '../sim/climb.ts';
import { EARTH_RADIUS, GEO_ALTITUDE, seaLevel } from '../sim/earth.ts';
import type { View } from '../world.ts';
import { beside, horizonDip, lookAlong } from './lens.ts';

const RAD = Math.PI / 180;
/** Metres above the sea that the camera keeps at least. */
const LOWEST = 1.5;
/** Of the camera from the tether, at sea level; higher up, it may go farther. */
const FARTHEST = 180e3;
/** A little beyond the counterweight, to look back from. */
const HIGHEST = 96.002e6;

/** Places to look from, relative to the climber: bearing in degrees, metres away and above, and what to look at. */
export const PLACES = [
  { name: 'Cabin', away: 4.2, above: 1.5, bearing: 90, yaw: 90, down: 0.6 },
  { name: 'Beside', away: 135, above: 34, bearing: 215, yaw: 35, down: 0 },
  { name: 'Above', away: 30, above: 330, bearing: 200, yaw: 20, down: 0 },
  { name: 'Below', away: 7, above: -60, bearing: 160, yaw: 0, down: 1 },
] as const;

/** While the climber is at the port, there is only sea below it. */
const FROM_THE_WATER = { away: 260, above: -9, bearing: 200, yaw: 20, down: 0 };

/** Where the hands are: 1 or -1 along each axis of the camera. */
export type Steering = { right: number; up: number; forward: number; fast: boolean; slow: boolean };

/** A camera that flies on its own, next to wherever the climber is. */
export class FreeCamera {
  /** Relative to the climber, in metres. */
  offset: Vec3 = [0, 0, 0];
  yaw = 0;
  pitch = 0;
  fov = 50;
  climber = 0;
  /** The day of the journey, and its hour. */
  day = 0;
  hour = 0;
  #velocity: Vec3 = [0, 0, 0];

  /** Continues from what the film shows. */
  leave(view: View, climber: number, days: number) {
    this.climber = climber;
    this.day = Math.floor(days);
    this.hour = (days - this.day) * 24;
    this.offset = add(view.eye, [0, -climber, 0]);
    const [x, y, z] = view.forward;
    // Straight down, the way up in the image tells where north is.
    const [ax, az] = Math.abs(y) > 0.999 ? [view.up[0], view.up[2]] : [x, z];
    this.yaw = Math.atan2(ax, -az) / RAD;
    this.pitch = Math.asin(clamp(y, -1, 1)) / RAD;
    this.fov = view.fov / RAD;
    this.#velocity = [0, 0, 0];
  }

  /** Moves to one of the `PLACES` next to the climber. */
  visit(index: number) {
    const chosen = PLACES[index];
    if (!chosen) return;
    const place = chosen.name === 'Below' && this.climber < 150 ? FROM_THE_WATER : chosen;
    this.offset = beside(0, place.bearing, place.away, place.above);
    this.yaw = place.yaw;
    // At the climber, or by a share of the way from the horizon down to the Earth.
    const dip = horizonDip(this.climber + place.above);
    const share = place.down;
    this.pitch = share
      ? -(dip * share + (share === 1 ? (90 - dip) * 0.55 : 0))
      : Math.atan2(4 - place.above, place.away) / RAD;
    this.fov = 58;
    this.#velocity = [0, 0, 0];
    this.#stayInBounds();
  }

  get days() {
    return this.day + this.hour / 24;
  }

  /** Moves climber and camera along the tether, and to the day on which the climber gets there. */
  goTo(altitude: number) {
    this.climber = clamp(altitude, DECK, GEO_ALTITUDE);
    this.day = Math.floor(dayAt(this.climber));
    this.#stayInBounds();
  }

  turn(right: number, up: number) {
    this.yaw += right;
    this.pitch = clamp(this.pitch + up, -89.9, 89.9);
  }

  get forward(): Vec3 {
    const [b, e] = [this.yaw * RAD, this.pitch * RAD];
    return [Math.sin(b) * Math.cos(e), Math.sin(e), -Math.cos(b) * Math.cos(e)];
  }

  update(dt: number, { right, up, forward, fast, slow }: Steering) {
    const ahead = this.forward;
    const side = normalize(cross(ahead, [0, 1, 0]));
    const wish = add(add(scale(ahead, forward), scale(side, right)), [0, up, 0]);
    // Far from anything, only great speed gets anywhere.
    const near = Math.min(
      Math.hypot(...this.offset),
      Math.max(this.offset[1] + this.climber, 0) + 30,
    );
    const speed = clamp(near * 0.7, 3, 4e6) * (fast ? 5 : 1) * (slow ? 0.2 : 1);
    const target = scale(normalize(wish), Math.hypot(...wish) > 0 ? speed : 0);
    const share = 1 - Math.exp(-dt / 0.35);
    this.#velocity = this.#velocity.map((v, i) => v + ((target[i] as number) - v) * share) as Vec3;
    this.offset = addScaled(this.offset, this.#velocity, dt);
    this.#stayInBounds();
  }

  #stayInBounds() {
    const [x, y, z] = this.offset;
    const reach = FARTHEST + Math.max(y + this.climber, 0) * 0.6;
    const away = Math.hypot(x, z);
    const share = away > reach ? reach / away : 1;
    const sea = seaLevel(Math.min(away * share, EARTH_RADIUS));
    const height = clamp(y + this.climber, sea + LOWEST, HIGHEST);
    this.offset = [x * share, height - this.climber, z * share];
  }

  view(): View {
    return lookAlong(add(this.offset, [0, this.climber, 0]), this.forward, this.fov);
  }
}
