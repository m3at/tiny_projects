import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { clamp, ramp } from '../math.ts';

const LATITUDE = 0.4;

/** Where something in the sky stands `angle` radians past its highest point; +x east, -z north. */
function direction(declination: number, angle: number): Vec3 {
  const east = -Math.cos(declination) * Math.sin(angle);
  const north =
    Math.cos(LATITUDE) * Math.sin(declination) -
    Math.sin(LATITUDE) * Math.cos(declination) * Math.cos(angle);
  const height =
    Math.sin(LATITUDE) * Math.sin(declination) +
    Math.cos(LATITUDE) * Math.cos(declination) * Math.cos(angle);
  return vec3.normalize([east, height, -north]);
}

/** Direction to the sun for a time of day at a subtropical latitude. */
export const sunDirection = (hour: number) => direction(0.15, ((hour - 12) / 12) * Math.PI);

/**
 * Direction to a moon that is nearly full: up before the sun has set, and down again an hour before it
 * rises, which leaves the end of the night to the stars.
 */
export const moonDirection = (hour: number) => direction(0.1, ((hour - 22.6) / 12) * Math.PI);

/**
 * Directions to the centre and to the pole of the Milky Way, which turn with the sun. It stands at its
 * best in the west at the end of the night.
 */
export function galacticAxes(sun: Vec3) {
  const [x, y, z] = sun;
  const angle = Math.atan2(-x, Math.cos(LATITUDE) * y + Math.sin(LATITUDE) * z);
  return {
    galaxy: direction(0.4325, angle + 3.1295),
    galaxyPole: direction(0.5676, angle - 1.2841),
  };
}

/** Illuminance above the atmosphere. */
const SUN = [20, 19.4, 18.4] as const;
/** Far more than the real 1/400,000 of the sun's, and as pale as eyes adapted to the dark see it. */
const MOON = [0.037, 0.043, 0.052] as const;

/** Heights of the sun between which moonlight takes over: the sun has left even the highest clouds. */
const DUSK = -0.07;
const NIGHT = -0.16;
/** How much longer than by the last daylight nights are exposed. */
const NIGHT_EXPOSURE = 14;

/**
 * Twilight fades tenfold with every three degrees that the sun sinks, which eyes hardly notice. Part of
 * that is made up for by exposure. The rest is more light than there is, so that the exposure of the
 * night, and with it the brightness of lamps, does not depend on when the moon is up.
 */
function twilight(height: number) {
  const share = Math.exp(Math.min(Math.max(height, -0.22) + 0.015, 0) / 0.027);
  const exposure = 1 / (share + (1 - share) / NIGHT_EXPOSURE);
  return { exposure, sunlight: 1 / (share * exposure) };
}

/** Rises from 0 to 1 while moonlight takes over. */
export const nightfall = (sun: Vec3) => ramp(DUSK, NIGHT, sun[1]);

/** What lights the scene: the sun until it is well below the horizon, then the moon. */
export function lighting(sun: Vec3, moon: Vec3) {
  const height = sun[1];
  const day = height > DUSK;
  const night = nightfall(sun);
  const moonlight = MOON.map((c) => c * night);
  const sunlight = SUN.map((c) => c * twilight(height).sunlight);
  return {
    light: day ? sun : moon,
    illuminance: day ? sunlight : moonlight,
    sunlight,
    moonlight,
    night,
  };
}

/** Baseline exposure that opens up as sun and moon set; adapt.wgsl refines it per view. */
export function exposureFor(sun: Vec3, moon: Vec3) {
  const height = sun[1];
  const day = ramp(-0.1, 0.35, height);
  const moonless = ramp(0.12, -0.03, moon[1]);
  const dark = 1 + 1.1 * moonless * nightfall(sun);
  return (0.46 + 1.6 * (1 - day) ** 3) * twilight(height).exposure * dark;
}

/**
 * Extinction per kilometre by ozone where it is densest. Red is usually given for 680 nm, which suits the
 * day. But what screens call red is close to 600 nm, where ozone absorbs most, and once the sun is down
 * its light has come such a long way through ozone that only this keeps the sky from turning purple.
 * That holds below the ozone; from high up it would turn the horizon olive.
 */
export function ozone(sun: Vec3, altitude: number) {
  const twilight = ramp(-0.015, -0.075, sun[1]);
  const below = clamp((28000 - altitude) / 16000, 0.25);
  return [0.65e-3 + 1.85e-3 * twilight * below, 1.881e-3, 0.085e-3] as const;
}
