import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { clamp, ramp } from '../math.ts';
import { nightfall } from '../render/celestial.ts';
import type { CockpitImage } from '../render/cockpit.ts';
import type { View } from '../render/renderer.ts';
import type { AircraftModel } from '../sim/airframe.ts';
import type { Aircraft } from '../sim/flight.ts';
import { drawFighter } from './fighter.ts';
import { PANELS } from './panels.ts';
import { Pen } from './pen.ts';
import { read, type Situation } from './readings.ts';

type Surroundings = Situation & {
  /** Width of the view relative to its height. */
  aspect: number;
  /** Direction to the sun. */
  sun: Vec3;
  /** How much of the sun the clouds around the aircraft hide, from 0 to 1. */
  cloud: number;
  /** Lightning: where it is relative to the pilot, in metres, and its brightness. */
  flash: readonly [x: number, y: number, z: number, brightness: number];
  /** Whether displays may flicker. */
  flicker: boolean;
};

const pen = new Pen();

/** The display in front of the pilot, or nothing while they look elsewhere. */
export function drawCockpit(
  model: AircraftModel,
  craft: Aircraft,
  view: View,
  surroundings: Surroundings,
): CockpitImage | undefined {
  const { aspect, sun, cloud, flicker } = surroundings;
  const [x, y, z, brightness] = surroundings.flash;
  const flash = 0.8 * brightness * Math.exp(-Math.hypot(x, y, z) / 2500);
  const scale = model === 'jet' ? 0.7 : Math.min(aspect / 0.85, 1);
  const readings = read(craft, view, surroundings, scale);
  const { nose, stalled, recovering, pullUp, assist, load, axes, side, time, power } = readings;
  const within = (v: Vec3): Vec3 => [
    vec3.dot(v, axes.right),
    vec3.dot(v, axes.up),
    -vec3.dot(v, axes.forward),
  ];
  const night = nightfall(sun);
  pen.clear();
  let look: Pick<CockpitImage, 'display' | 'origin' | 'ink' | 'warning' | 'lamplight'>;
  if (model === 'jet') {
    if (!nose) return undefined;
    drawFighter(pen, readings);
    look = {
      display: 'glass',
      origin: nose,
      ink: [0.3, 1, 0.45].map((c) => c * (1 - 0.45 * night)),
      warning: [1, 0.35, 0.2],
      lamplight: [0, 0, 0],
    };
  } else {
    PANELS[model].draw(pen, readings);
    // The top of the panel hides the lower third of the view.
    const origin = [0, -0.31 - 0.385 * scale] as const;
    const seaplane = model === 'seaplane';
    look = {
      display: model,
      origin,
      ink: seaplane ? [0.9, 0.93, 0.92] : [0.93, 0.89, 0.78],
      warning: seaplane ? [1, 0.38, 0.08] : [1, 0.3, 0.12],
      lamplight: seaplane ? [0.45, 0.85, 1] : [1, 0.62, 0.3],
    };
  }
  // Only the hardest turns and nearby lightning disturb the electronics.
  const strain = clamp((Math.abs(load) - 12) / 30, 0, 0.3) + (stalled ? 0.15 : 0) + flash;
  return {
    ...look,
    pen,
    scale,
    time: flicker ? time : 0,
    disturbance: flicker ? Math.min(strain, 1) : 0,
    sun: within(sun),
    up: within([0, 1, 0]),
    side: within(side),
    ...daylight(sun[1], cloud, flash, night),
    power,
    tangent: Math.tan(view.fov / 2),
    viewRight: within(view.right),
    viewUp: within(view.up),
    viewForward: within(view.forward),
    lamps: [
      stalled || recovering,
      pullUp,
      !assist,
      model === 'seaplane' ? readings.immersion : readings.tank,
    ].map(Number),
  };
}

/** Colours of the light on the cockpit. The camera adapts to the time of day, so nights are not black. */
function daylight(height: number, cloud: number, flash: number, night: number) {
  const blend = (a: number[], b: number[], t: number) =>
    a.map((from, i) => from + ((b[i] ?? 0) - from) * t);
  const dusk = blend([0.1, 0.11, 0.17], [0.62, 0.54, 0.56], ramp(-0.25, 0, height));
  const dawn = blend(dusk, [0.03, 0.038, 0.055], night);
  const direct = ramp(-0.03, 0.12, height) * (1 - cloud);
  return {
    skylight: blend(dawn, [0.72, 0.82, 0.95], ramp(0, 0.35, height)).map((c) => c + flash),
    sunlight: blend([1.1, 0.5, 0.2], [1.1, 1, 0.86], ramp(0, 0.4, height)).map((c) => c * direct),
  };
}
