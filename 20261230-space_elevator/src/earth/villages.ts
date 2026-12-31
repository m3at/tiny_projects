import { Uniform } from '../gpu/layout.ts';
import type { Resources } from '../gpu/pass.ts';
import { smoothstep } from '../math.ts';
import { EARTH_RADIUS } from '../sim/earth.ts';
import type { World } from '../world.ts';

type Village = readonly [x: number, y: number, people: number, lighthouse?: number];

/**
 * The inhabited islands of the southernmost atolls: kilometres east and north of the anchor, and how many live there.
 * They lie up to 6 km from their true places, on the reefs as geography.bin has them, which are off by that much. That
 * two have a lighthouse, and the seconds between its flashes, is made up.
 */
export const VILLAGES: readonly Village[] = [
  // Huvadhu, from the corner nearest to the anchor around its rim.
  [1, 42.9, 1600, 7.5], // Gemanafushi
  [1.9, 45.5, 600], // Kanduhulhudhoo
  [2.2, 51, 500], // Kondey
  [-7.4, 35.4, 1900], // Gadhdhoo
  [-27.9, 30.6, 900], // Vaadhoo
  [-37, 22.6, 1300], // Faresmaathodaa
  [-41.5, 22.6, 1100], // Fiyoaree
  [-44.7, 24.9, 700], // Rathafandhoo
  [-51.4, 29.5, 900], // Nadallaa
  [-62.2, 49.6, 900], // Hoandeddhoo
  [-59.8, 63.4, 7000], // Thinadhoo
  [-37.8, 89.2, 1100], // Kolamaafushi
  [-13.2, 83.8, 3500], // Villingili
  [-13, 80.6, 1500], // Kooddoo
  [-12.6, 78, 900], // Maamendhoo
  [-7.4, 68.8, 1000], // Nilandhoo
  [-6, 67.4, 1100], // Dhaandhoo
  [-33, 61.8, 600], // Dhevvadhoo
  // Fuvahmulah
  [-6.7, -32.9, 12000],
  // Addu
  [-44, -68.3, 14000], // Hithadhoo
  [-41.8, -73.6, 4000], // Maradhoo and Feydhoo
  [-37, -76.4, 2500, 10], // Gan
  [-28.6, -65.8, 5000], // Hulhudhoo and Meedhoo
];

/** Kilometres above the sea. */
const LAMPS = 0.012;
/** What a village of 1000 gives at a distance of 1 km, in the unit of `frame.sunlight`. */
const LIGHT = 1.1e-6;
/** Of haze at the sea, per kilometre, and the height over which it thins out. */
const HAZE = [0.021, 0.028, 0.041] as const;
const HAZE_KM = 1.6;

/** How far a light just above the sea is seen from a height, both in kilometres, as the air bends it. */
export const horizonOf = (height: number) =>
  Math.sqrt(2 * 1.15 * (EARTH_RADIUS / 1e3)) * (Math.sqrt(Math.max(height, 0)) + Math.sqrt(LAMPS));

/** The lights of islands around the anchor, for villages.wgsl. */
export class Villages {
  readonly resources: Resources;
  readonly #uniform: Uniform;

  constructor(device: GPUDevice, source: string) {
    this.#uniform = new Uniform(device, source, 'Villages');
    this.resources = { villages: this.#uniform.binding };
  }

  update({ view: { eye }, sun, time }: World) {
    const radius = EARTH_RADIUS / 1e3;
    const [x, y, z] = eye.map((v) => v / 1e3) as [number, number, number];
    const height = Math.hypot(x, y + radius, z) - radius;
    // From the dusk to the dawn. From higher up the maps have the lamps of the continents only.
    const lit = smoothstep(-0.02, -0.055, sun[1]) * smoothstep(400, 150, height);
    const places: number[][] = [];
    const lights: number[][] = [];
    if (lit > 0) {
      for (const [index, [east, north, people, period]] of VILLAGES.entries()) {
        const away = Math.hypot(east, north);
        const sine = ((radius + LAMPS) * Math.sin(away / radius)) / away;
        const place = [
          east * sine - x,
          (radius + LAMPS) * Math.cos(away / radius) - radius - y,
          -north * sine - z,
        ];
        const distance = Math.hypot(...place);
        const risen = smoothstep(0, 3, horizonOf(height) - distance);
        if (risen === 0) continue;
        const depth =
          distance * Math.min(1, (HAZE_KM / height) * (1 - Math.exp(-height / HAZE_KM)));
        const strength = LIGHT * (people / 1000) ** 0.8 * lit * risen;
        const since = period ? (time % period) - 0.5 : 9;
        places.push([...place, index]);
        lights.push([
          ...HAZE.map((k) => strength * Math.exp(-k * depth)),
          7 * Math.exp(-((since / 0.16) ** 2)),
        ]);
      }
    }
    this.#uniform.set({ height, count: places.length, places, lights });
  }
}
