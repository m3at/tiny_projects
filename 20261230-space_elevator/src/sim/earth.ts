/** Metres. */
export const EARTH_RADIUS = 6378137;
export const GEO_ALTITUDE = 35786000;
const GM = 3.986004418e14;
const SPIN = 7.2921159e-5;

/** What is felt as weight on the tether, in m/s², less the centrifugal force. Negative beyond geostationary height. */
export function weight(altitude: number) {
  const r = EARTH_RADIUS + altitude;
  return GM / (r * r) - SPIN * SPIN * r;
}

/** Where the sea is at some distance from the tether, relative to its foot: the Earth curves away below the horizon. */
export const seaLevel = (away: number) =>
  -(away * away) / (EARTH_RADIUS + Math.sqrt(EARTH_RADIUS ** 2 - away * away));
