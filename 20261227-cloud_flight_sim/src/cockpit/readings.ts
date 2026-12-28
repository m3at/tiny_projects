import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { clamp, ramp } from '../math.ts';
import type { View } from '../render/renderer.ts';
import { type Aircraft, bodyAxes, instruments, SOUND } from '../sim/flight.ts';
import type { Spot } from './pen.ts';

/** What the displays show, and where the world is behind them. */
export type Readings = ReturnType<typeof read>;

export type Situation = {
  assist: boolean;
  throttle: number;
  /** Height of the land or water below. */
  ground: number;
};

/** `scale` is the size of the display, whose middle is where the nose points. */
export function read(
  craft: Aircraft,
  view: View,
  { assist, throttle, ground }: Situation,
  scale: number,
) {
  const { speed, altitude, climb, heading, pitch, bank } = instruments(craft);
  const axes = bodyAxes(craft.attitude);
  const { right, up, forward } = axes;
  const path = vec3.scale(craft.velocity, 1 / Math.max(speed, 1));
  const height = altitude - ground;
  /** How firmly the air holds what tells its direction, which would swing around on a hull that rocks on the waves. */
  const wind = ramp(4, 12, speed);

  const tan = Math.tan(view.fov / 2);
  /** Where a direction is on the screen, unless it is behind. */
  const project = (direction: Vec3): Spot | undefined => {
    const depth = vec3.dot(direction, view.forward);
    if (depth < 0.1) return undefined;
    const size = 1 / (depth * tan);
    return [vec3.dot(direction, view.right) * size, vec3.dot(direction, view.up) * size];
  };
  const nose = project(forward);
  /** The same relative to the display. */
  const locate = (direction: Vec3): Spot | undefined => {
    const spot = project(direction);
    return spot && nose && [(spot[0] - nose[0]) / scale, (spot[1] - nose[1]) / scale];
  };

  // Directions at a given steepness ahead, and to its side, for a horizon and a pitch ladder.
  const level = vec3.normalize([forward[0], 0, forward[2]]);
  const side: Vec3 = [-level[2], 0, level[0]];
  const rung = (steepness: number, aside: number) => {
    const ahead = vec3.addScaled(vec3.scale(level, Math.cos(steepness)), side, aside * scale);
    return locate(vec3.add(ahead, [0, Math.sin(steepness), 0]));
  };

  return {
    /** In km/h, and relative to the speed of sound. */
    speed: speed * 3.6,
    mach: speed / SOUND,
    altitude,
    /** Above land or water, in metres. */
    height,
    climb,
    /** In radians. */
    heading,
    pitch,
    bank,
    alpha: wind * Math.atan2(-vec3.dot(path, up), vec3.dot(path, forward)),
    slip: wind * Math.asin(clamp(vec3.dot(path, right), -1, 1)),
    load: craft.load,
    throttle,
    power: craft.power,
    afterburner: craft.afterburner,
    assist,
    stalled: craft.stalled,
    recovering: craft.recovering,
    /** The surface is seconds away, and nobody but the pilot will do anything about it. */
    pullUp: !assist && climb < -5 && height / -climb < 3.5,
    time: craft.time,
    /** Share of the tanks that is full, what flows in per second, and whether the hull is on the water. */
    tank: craft.tank,
    flow: craft.flow,
    settled: craft.settled,
    axes,
    side,
    /** In the view. */
    nose,
    /** Where the aircraft is going, on the display. */
    path: locate(path),
    rung,
  };
}
