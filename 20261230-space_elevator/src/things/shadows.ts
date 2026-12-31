import { addScaled, cross, dot, normalize, subtract, type Vec3 } from '../linear/vec3.ts';
import { GEO_ALTITUDE } from '../sim/earth.ts';
import type { World } from '../world.ts';
import { ahead, onRibbon } from './placer.ts';
import { COUNTERWEIGHT, CRADLE } from './places.ts';

/** Radians that the sun may move before a map is drawn anew: a millimetre in the shadow of a thing 3 m away. */
const HOLD = 3e-4;

/** Part of a map's plane: its middle relative to the camera, and half its width. */
type Square = { half: number; centre: Vec3 };

/** What the two maps cover: a wide one, and one for what is close to the camera or matters most. */
function squares(world: World): [Square, Square] {
  const { view, climber } = world;
  const { eye } = view;
  const at = (half: number, height: number): Square => ({ half, centre: onRibbon(view, height) });
  const before = (half: number, distance: number) => ({ half, centre: ahead(view, distance) });
  if (world.inside) return [at(7.4, climber + 1.2), before(1.3, 0.75)];
  for (const [height, half] of [
    [CRADLE, 38],
    [COUNTERWEIGHT, 46],
  ] as const) {
    if (Math.abs(eye[1] - height) < 3000) return [at(half, height), before(12, 11)];
  }
  const fromStation = Math.hypot(...onRibbon(view, GEO_ALTITUDE + 15));
  if (fromStation < 3000) {
    const hub = at(62, GEO_ALTITUDE - 25);
    return [at(190, GEO_ALTITUDE + 15), fromStation < 220 ? before(45, 42) : hub];
  }
  const away = Math.hypot(...onRibbon(view, climber));
  if (eye[1] > 3000 || (away < 400 && climber > 400)) {
    return [at(66, climber + 18), at(13, climber + 7)];
  }
  return [at(215, 30), Math.hypot(...eye) > 420 ? at(75, 40) : before(40, 34)];
}

/** Where the light comes from, and which of the maps have to be drawn for it. */
export class ShadowView {
  /** Pixels along a side of a map. */
  readonly size: number;
  light: Vec3 = [0, 1, 0];
  right: Vec3 = [1, 0, 0];
  up: Vec3 = [0, 0, -1];
  squares: [Square, Square] = [
    { half: 1, centre: [0, 0, 0] },
    { half: 1, centre: [0, 0, 0] },
  ];
  stale: [boolean, boolean] = [true, true];
  /** Whether the close map takes all triangles. */
  detailed = false;
  readonly #drawn: [string, string] = ['', ''];

  constructor(size: number) {
    this.size = size;
  }

  /**
   * `scene` tells what else decides on the shadows: a map is only drawn anew when that, the light, or what it covers
   * changes. It is empty where something always moves.
   */
  update(world: World, light: Vec3, scene: string) {
    if (dot(light, this.light) < Math.cos(HOLD)) this.#face(light);
    this.detailed = world.inside;
    this.squares = squares(world);
    // Most things stand still relative to the climber or to the sea.
    const { climber, view } = world;
    const near = Math.hypot(...onRibbon(view, climber)) < 400 && climber > 20;
    const still = onRibbon(view, near ? climber : 0);
    this.squares.forEach((square, i) => {
      // In steps of whole pixels, so that edges do not crawl while the camera moves.
      const texel = (2 * square.half) / this.size;
      const steps = [this.right, this.up].map((axis) => {
        const from = dot(subtract(square.centre, still), axis);
        const step = Math.round(from / texel);
        square.centre = addScaled(square.centre, axis, step * texel - from);
        return step;
      });
      const key = [...steps, square.half, near, ...this.light, scene].join();
      this.stale[i] = scene === '' || key !== this.#drawn[i];
      this.#drawn[i] = key;
    });
  }

  #face(light: Vec3) {
    this.light = light;
    this.right = normalize(cross(Math.abs(light[1]) > 0.99 ? [0, 0, 1] : [0, 1, 0], light));
    this.up = cross(light, this.right);
  }

  /** Where nothing is large enough to see its shadows, or where they would be all there is. */
  none(light: Vec3) {
    this.#face(light);
    // Maps that cover nothing leave everything lit.
    for (const square of this.squares) square.half = 1e-6;
    this.stale = [false, false];
    this.#drawn[0] = this.#drawn[1] = '';
  }

  /** Whether a ball around a point relative to the camera casts a shadow into a map that is about to be drawn. */
  reaches(map: 0 | 1, p: Vec3, radius: number) {
    if (!this.stale[map]) return false;
    const { half, centre } = this.squares[map];
    const q = subtract(p, centre);
    return (
      Math.abs(dot(q, this.right)) < half + radius && Math.abs(dot(q, this.up)) < half + radius
    );
  }
}
