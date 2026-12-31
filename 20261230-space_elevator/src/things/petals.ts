import { dot, normalize, type Vec3 } from '../linear/vec3.ts';
import { clamp } from '../math.ts';

/** Height of the hinges above the origin of a climber, as in petals.wgsl. */
export const HINGES = 8.1;

const ease = (a: number, b: number, x: number) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

/**
 * Shapes of the eight petals for the shader: elevation of the mast at its root, how folded, twist, curvature.
 * `open` goes from a bud, 0, to a flower, 1. Below the dip of the horizon there is no sun to follow.
 */
export function petalShapes(open: number, sun: Vec3, dip: number) {
  return Array.from({ length: 8 }, (_, k) => {
    // They do not all move at once.
    const late = 0.12 * ((k * 5) % 8) * 0.125;
    const own = clamp((open - late) / (1 - 0.12), 0, 1);
    const spread = ease(0, 0.75, own);
    const unfold = ease(0.35, 1, own);
    const azimuth = ((k + 0.5) * Math.PI) / 4;
    // A bud leans in a little and curves back up; a flower is a shallow bowl.
    const elevation = 1.615 + (0.2 - 1.615) * spread;
    const curve = 0.0 + 0.34 * spread;
    const middle = elevation + curve / 2;
    const flat: Vec3 = [
      -Math.cos(azimuth) * Math.sin(middle),
      Math.cos(middle),
      -Math.sin(azimuth) * Math.sin(middle),
    ];
    const side: Vec3 = [-Math.sin(azimuth), 0, Math.cos(azimuth)];
    const s = normalize(sun);
    // The normal is flat cos - side sin of the twist.
    let twist = Math.atan2(-dot(s, side), Math.max(dot(s, flat), 0.25));
    if (sun[1] < dip) twist = 0;
    return [elevation, 1 - unfold, clamp(twist, -0.75, 0.75) * unfold * unfold, curve] as const;
  });
}

/** As in petals.wgsl. */
const [ALONG, ACROSS, BARS, STEPS, SIDES] = [75, 48, 33, 16, 5];

/** A stretch of indices: those of the film, and after them those of the bars that hold it. */
export type PetalMesh = { first: number; film: number; bars: number };

/** Triangles of a petal, `fine` for close by, and with two fifths of them for afar and for shadows. */
export function petalIndices() {
  const indices: number[] = [];
  const level = (across: number, steps: number): PetalMesh => {
    const first = indices.length;
    const quad = (a: number, b: number, c: number, d: number) => indices.push(a, b, c, a, c, d);
    const row = ACROSS + 1;
    for (let i = 0; i < ALONG; i++) {
      for (let j = 0; j < ACROSS; j += across) {
        const at = i * row + j;
        quad(at, at + row, at + row + across, at + across);
      }
    }
    const film = indices.length - first;
    for (let bar = 0; bar < BARS; bar++) {
      // The mast and the two cords along the rims are curved; the ribs between them hardly are.
      const step = bar === 0 || bar >= BARS - 2 ? 1 : steps;
      for (let i = 0; i < STEPS; i += step) {
        const at = (ALONG + 1) * row + (bar * (STEPS + 1) + i) * SIDES;
        const end = at + step * SIDES;
        for (let j = 0; j < SIDES; j++) {
          const next = (j + 1) % SIDES;
          quad(at + j, end + j, end + next, at + next);
        }
      }
    }
    return { first, film, bars: indices.length - first - film };
  };
  // Folded, the film has 12 pleats, which 24 strips just about show.
  const levels = { fine: level(1, 1), coarse: level(2, 4) };
  return { indices: new Uint32Array(indices), levels };
}
