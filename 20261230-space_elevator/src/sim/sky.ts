import { normalize, type Vec3 } from '../linear/vec3.ts';

/** Longitude of the anchor in degrees. */
export const SITE_LONGITUDE = 73.5;
const RAD = Math.PI / 180;
/** Days since J2000 at midnight, local mean time, of the day of departure: 13 March 2076. */
const EPOCH = Date.UTC(2076, 2, 13) / 864e5 - 10957.5 - SITE_LONGITUDE / 360;

type Equatorial = readonly [x: number, y: number, z: number];
/** Rows that turn equatorial directions of the date into the site frame (x east, y up, z south). */
export type SkyFrame = readonly [vernal: Vec3, quarter: Vec3, pole: Vec3];

const fromEcliptic = (longitude: number, latitude: number, tilt: number): Equatorial => {
  const [sl, cl, sb, cb] = [
    Math.sin(longitude),
    Math.cos(longitude),
    Math.sin(latitude),
    Math.cos(latitude),
  ];
  const [y, z] = [sl * cb, sb];
  return [
    cl * cb,
    y * Math.cos(tilt) - z * Math.sin(tilt),
    y * Math.sin(tilt) + z * Math.cos(tilt),
  ];
};

/** Where the equinox, the point 90° east of it, and the celestial pole are, seen from the anchor. */
export function skyFrame(days: number): SkyFrame {
  const d = EPOCH + days;
  const sidereal = (280.46061837 + 360.98564736629 * d + SITE_LONGITUDE) * RAD;
  // Right ascension a is at the hour angle sidereal - a, and up is where that is 0.
  const [s, c] = [Math.sin(sidereal), Math.cos(sidereal)];
  return [
    [-s, c, 0],
    [c, s, 0],
    [0, 0, -1],
  ];
}

export function toSite([x, y, z]: Equatorial, [a, b, c]: SkyFrame): Vec3 {
  return [0, 1, 2].map(
    (i) => (a[i] as number) * x + (b[i] as number) * y + (c[i] as number) * z,
  ) as Vec3;
}

/** Directions of sun and moon from the centre of the Earth, to about 0.02° and 0.2°, and the distance of the moon. */
export function sunAndMoon(days: number, centreToEye: Vec3) {
  const d = EPOCH + days;
  const tilt = (23.4393 - 3.563e-7 * d) * RAD;
  const frame = skyFrame(days);

  const g = (357.529 + 0.98560028 * d) * RAD;
  const sunLongitude =
    (280.459 + 0.98564736 * d + 1.915 * Math.sin(g) + 0.02 * Math.sin(2 * g)) * RAD;
  const sun = toSite(fromEcliptic(sunLongitude, 0, tilt), frame);

  // The largest terms of the theory of the moon (Meeus, chapter 47).
  const mean = 218.316 + 13.17639648 * d;
  const m = (134.963 + 13.06499295 * d) * RAD;
  const f = (93.272 + 13.22935024 * d) * RAD;
  const e = (297.85 + 12.19074912 * d) * RAD;
  const longitude =
    mean +
    6.289 * Math.sin(m) +
    1.274 * Math.sin(2 * e - m) +
    0.658 * Math.sin(2 * e) +
    0.214 * Math.sin(2 * m) -
    0.186 * Math.sin(g) -
    0.114 * Math.sin(2 * f);
  const latitude =
    5.128 * Math.sin(f) +
    0.281 * Math.sin(m + f) +
    0.278 * Math.sin(m - f) +
    0.173 * Math.sin(2 * e - f);
  const distance =
    385001e3 - 20905e3 * Math.cos(m) - 3699e3 * Math.cos(2 * e - m) - 2956e3 * Math.cos(2 * e);
  const centre = toSite(fromEcliptic(longitude * RAD, latitude * RAD, tilt), frame);
  const toMoon = centre.map((x, i) => x * distance - (centreToEye[i] as number)) as Vec3;
  return {
    sun: normalize(sun),
    moon: normalize(toMoon),
    moonDistance: Math.hypot(...toMoon),
    frame,
  };
}
