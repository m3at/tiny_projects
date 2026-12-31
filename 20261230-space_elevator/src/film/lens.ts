import { add, lerp as blend, normalize, scale, subtract, type Vec3 } from '../linear/vec3.ts';
import { lerp, smoothstep } from '../math.ts';
import { EARTH_RADIUS } from '../sim/earth.ts';
import type { View } from '../world.ts';

const RAD = Math.PI / 180;

/** A direction from a compass bearing (0 north, 90 east) and an elevation, in degrees. */
export function towards(bearing: number, elevation = 0): Vec3 {
  const [b, e] = [bearing * RAD, elevation * RAD];
  return [Math.sin(b) * Math.cos(e), Math.sin(e), -Math.cos(b) * Math.cos(e)];
}

/** Degrees that the horizon lies below eye level. */
export const horizonDip = (altitude: number) =>
  Math.acos(EARTH_RADIUS / (EARTH_RADIUS + Math.max(altitude, 0))) / RAD;

/** A point beside the tether: metres away in a direction, at a height relative to that of the climber. */
export const beside = (climber: number, bearing: number, away: number, above: number): Vec3 => {
  const [x, , z] = towards(bearing);
  return [x * away, climber + above, z * away];
};

const upFor = (forward: Vec3): Vec3 => {
  // Looking along the tether, north is up, and in between the change is gradual.
  const steep = smoothstep(0.985, 0.9995, Math.abs(forward[1]));
  return normalize(blend([0, 1, 0], [0, 0, -1], steep));
};

export const lookAt = (eye: Vec3, target: Vec3, fov: number, up?: Vec3): View => {
  const forward = normalize(subtract(target, eye));
  return { eye, forward, up: up ?? upFor(forward), fov: fov * RAD };
};

export const lookAlong = (eye: Vec3, forward: Vec3, fov: number, up?: Vec3): View => ({
  eye,
  forward,
  up: up ?? upFor(forward),
  fov: fov * RAD,
});

/** The slow, barely noticeable sway of a camera that someone holds, in degrees. */
export function sway(view: View, time: number, degrees: number): View {
  const wave = (a: number, b: number) =>
    Math.sin(time * 0.31 * a + b) * 0.6 + Math.sin(time * 0.83 * a + b * 2.3) * 0.25;
  const side = normalize([-view.forward[2], 0, view.forward[0] + 1e-9]);
  const shift = add(
    scale(side, wave(1, 0.4) * degrees * RAD),
    scale(view.up, wave(1.13, 2.1) * degrees * RAD),
  );
  return { ...view, forward: normalize(add(view.forward, shift)) };
}

/** Eases between two numbers with a soft start and end. */
export const ease = (a: number, b: number, t: number) => lerp(a, b, smoothstep(0, 1, t));
/** Numbers whose ratio matters, such as altitudes. */
export const zoom = (a: number, b: number, t: number) =>
  Math.exp(lerp(Math.log(a), Math.log(b), t));
