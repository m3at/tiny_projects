/** Same as in hash.wgsl. */
export function hash22(x: number, y: number, seed: number): [number, number, number, number] {
  const v = [x, y, seed, x ^ 0x9e3779b9].map((n) => (Math.imul(n, 1664525) + 1013904223) | 0);
  let [a = 0, b = 0, c = 0, d = 0] = v;
  const mix = () => {
    a = (a + Math.imul(b, d)) | 0;
    b = (b + Math.imul(c, a)) | 0;
    c = (c + Math.imul(a, b)) | 0;
    d = (d + Math.imul(b, c)) | 0;
  };
  mix();
  [a, b, c, d] = [a ^ (a >>> 16), b ^ (b >>> 16), c ^ (c >>> 16), d ^ (d >>> 16)];
  mix();
  const unit = (n: number) => (n >>> 8) / 2 ** 24;
  return [unit(a), unit(b), unit(c), unit(d)];
}
