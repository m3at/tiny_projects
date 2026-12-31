export const clamp = (x: number, low = 0, high = 1) => Math.min(Math.max(x, low), high);
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
/** Rises evenly from 0 at `from` to 1 at `to`, which may be the smaller one. */
export const ramp = (from: number, to: number, x: number) => clamp((x - from) / (to - from));
/** The same with a soft start and end, as in WGSL. */
export const smoothstep = (from: number, to: number, x: number) => {
  const t = ramp(from, to, x);
  return t * t * (3 - 2 * t);
};
