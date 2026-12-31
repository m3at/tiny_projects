/** Lamps of the port that the sea mirrors, in metres, as tools/blender/port.py places them. */

export const WARM = [1, 0.56, 0.235] as const;

/** For `lampList` in sea.wgsl: place, power, tint, and whether the ring hides it from the open sea. */
export function portLamps() {
  const out: number[] = [];
  const add = (
    r: number,
    degrees: number,
    y: number,
    power: number,
    within: boolean,
    tint: readonly number[] = WARM,
  ) => {
    const a = (degrees * Math.PI) / 180;
    out.push(r * Math.cos(a), y, r * Math.sin(a), power, ...tint, Number(within));
  };
  const lantern = 0.55;
  for (let k = 0; k < 64; k++) {
    const a = (k * 360) / 64;
    if (Math.abs(a - 90) > 8) add(181.1, a, 4.6, lantern, true);
  }
  for (let k = 0; k < 32; k++) add(61.6, (k + 0.5) * 11.25, 5.55, lantern, true);
  // The hall between its floor and its roof.
  for (let k = 0; k < 12; k++) add(54, k * 30 + 8, 8.6, 5, true);
  // The tower, as a few lamps one above the other.
  for (let k = 0; k < 7; k++) add(0.1, 0, 20 + 12 * k, 62 - 5 * k, false);
  add(187, 81.6, 16.4, 1.6, false, [1, 0.03, 0.015]);
  add(187, 98.4, 16.4, 1.6, false, [0.05, 1, 0.35]);
  return new Float32Array(out);
}
