export type Weights = {
  /** Per-feature standardisation. */
  mean: number[];
  scale: number[];
  /** Dense layers; `weights` is row-major [outputs][inputs]. */
  layers: { weights: number[][]; bias: number[] }[];
};

const literal = (n: number) => {
  const s = n.toPrecision(6);
  return /[.e]/.test(s) ? s : `${s}.0`;
};
const vec4 = (v: number[]) =>
  `vec4f(${Array.from({ length: 4 }, (_, i) => literal(v[i] ?? 0)).join(', ')})`;

/**
 * Compiles the network to straight-line WGSL with constant weights, which GPUs handle far better
 * than indexing a weight buffer. Hidden layers use a squared ReLU and the outputs are
 * squared to stay positive.
 */
export function networkWgsl(weights: Weights | null): string {
  if (!weights) {
    return `fn network(x: array<f32, 24>) -> vec2f { return vec2f(x[0], 0.5); }`;
  }
  const { mean, scale, layers } = weights;
  const inputs = mean.length;
  const body: string[] = [];

  let width = Math.ceil(inputs / 4);
  for (let i = 0; i < width; i++) {
    const at = [0, 1, 2, 3].map((k) => (i * 4 + k < inputs ? `x[${i * 4 + k}]` : '0.0'));
    const slice = (v: number[]) => vec4(v.slice(i * 4, i * 4 + 4));
    body.push(`let l0_${i} = (vec4f(${at.join(', ')}) - ${slice(mean)}) * ${slice(scale)};`);
  }
  layers.forEach(({ weights: w, bias }, l) => {
    const outputs = Math.ceil(bias.length / 4);
    for (let o = 0; o < outputs; o++) {
      const terms = Array.from({ length: width * 4 }, (_, i) => {
        const column = vec4([0, 1, 2, 3].map((r) => w[o * 4 + r]?.[i] ?? 0));
        return `${column} * l${l}_${i >> 2}.${'xyzw'[i % 4]}`;
      });
      const sum = `${vec4(bias.slice(o * 4, o * 4 + 4))} + ${terms.join('\n    + ')}`;
      const last = l === layers.length - 1;
      body.push(`let s${l}_${o} = ${last ? sum : `max(${sum}, vec4f(0.0))`};`);
      body.push(`let l${l + 1}_${o} = s${l}_${o} * s${l}_${o};`);
    }
    width = outputs;
  });
  body.push(`return l${layers.length}_0.xy;`);
  return `fn network(x: array<f32, ${inputs}>) -> vec2f {
  ${body.join('\n  ')}
}`;
}
