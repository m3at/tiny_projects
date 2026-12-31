import { clamp, lerp } from '../math.ts';
import { EARTH_RADIUS, GEO_ALTITUDE, weight } from './earth.ts';
import { sunAndMoon } from './sky.ts';

/** Days since the midnight before departure. It is 05:33 then, and still dark at sea. */
export const DEPARTURE = 5.55 / 24;
/** Below, power comes along the ribbon. Above, from the petals. */
export const PETALS_OPEN = 40e3;
/** Height of the cabin's floor above the sea while people board, in metres. */
export const DECK = 14;
const SPEED_LIMIT = 250 / 3.6;
/** The ribbon is thinnest where there is air, so the climber goes slowly there, however light. */
const SPEED_IN_AIR = 30;
/** What reaches the wheels, per kilogram, in W/kg. */
const POWER = 240;
const STEP = 60 / 86400;

/** Whether the sun reaches a point of the tether. */
export function sunlit(days: number, altitude: number) {
  const r = EARTH_RADIUS + altitude;
  const { sun } = sunAndMoon(days, [0, r, 0]);
  return sun[1] > 0 || r * Math.hypot(sun[0], sun[2]) > EARTH_RADIUS;
}

/** Power divided by weight, so the climber gets faster as it gets lighter, until its wheels cannot. */
export function topSpeed(altitude: number) {
  const v = Math.min(SPEED_LIMIT, POWER / Math.max(weight(altitude), 1e-3));
  return altitude < PETALS_OPEN ? Math.min(v, SPEED_IN_AIR) : v;
}

/** Altitudes every STEP since departure. */
const altitudes = [DECK];
for (let h = DECK, t = DEPARTURE; h < GEO_ALTITUDE; t += STEP) {
  const running = h < PETALS_OPEN || sunlit(t, h);
  h += running ? topSpeed(h) * STEP * 86400 : 0;
  altitudes.push(Math.min(h, GEO_ALTITUDE));
}

export const ARRIVAL = DEPARTURE + (altitudes.length - 1) * STEP;

/** Altitude of the climber in metres on a day of the journey. */
export function altitudeAt(days: number) {
  const at = clamp((days - DEPARTURE) / STEP, 0, altitudes.length - 1);
  const i = Math.min(Math.floor(at), altitudes.length - 2);
  return lerp(altitudes[i] as number, altitudes[i + 1] as number, at - i);
}

/** The first moment at which the climber is that high. */
export function dayAt(altitude: number) {
  let [low, high] = [0, altitudes.length - 1];
  while (high - low > 1) {
    const mid = (low + high) >> 1;
    if ((altitudes[mid] as number) < altitude) low = mid;
    else high = mid;
  }
  const [a, b] = [altitudes[low] as number, altitudes[high] as number];
  return DEPARTURE + (low + clamp((altitude - a) / Math.max(b - a, 1e-6))) * STEP;
}

/** Metres per second. */
export const speedAt = (days: number) =>
  (altitudeAt(days + STEP / 2) - altitudeAt(days - STEP / 2)) / (STEP * 86400);
