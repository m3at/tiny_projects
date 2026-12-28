import type { Vec3 } from '../linear/vec3.ts';
import { type Island, nearestIsland } from './islands.ts';

/** Height in metres at which air that high islands push up condenses. */
const ALTITUDE = 5700;
/** Radius in metres of the smallest islands with a cap, whose peaks rise above 1000 m. */
const HIGH = 2700;
/** Distances in metres between which caps fade away; there is only ever one, over the nearest island. */
const FADE = [42000, 55000] as const;

const isHigh = ({ kind, radius }: Island) => kind !== 'atoll' && radius > HIGH;

/** The smooth cap above the nearest high island: its place relative to the camera, and its radius. */
export function capFrom(camera: Vec3) {
  const found = nearestIsland(camera, isHigh, FADE);
  if (!found) return [0, 0, 0, 0] as const;
  const { island, presence } = found;
  const [x, y, z] = camera;
  return [island.x - x, ALTITUDE - y, island.z - z, (1500 + island.radius) * presence] as const;
}
