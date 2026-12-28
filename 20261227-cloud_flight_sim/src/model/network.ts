/** In whole numbers, which the network is trained to do with. */
export type Weights = {
  /** For every input, in quarters. */
  scale: number[];
  /** Dense layers in 1/64; `weights` is row-major [outputs][inputs]. */
  layers: { weights: number[][]; bias: number[] }[];
};

const vec4 = (v: number[], unit: number) =>
  `vec4f(${[0, 1, 2, 3].map((i) => ((v[i] ?? 0) * unit).toFixed(6)).join(', ')})`;

/**
 * Compiles the network to WGSL with constant weights and next to no branches, which GPUs handle far
 * better than indexing a weight buffer. Hidden layers use a squared ReLU and the outputs are
 * squared to stay positive.
 */
export function networkWgsl(weights: Weights | null): string {
  if (!weights) {
    return `fn network(x: array<f32, 24>) -> vec2f { return vec2f(x[0], 0.5); }`;
  }
  const { scale, layers } = weights;
  const inputs = scale.length;
  const body: string[] = [];

  let width = Math.ceil(inputs / 4);
  for (let i = 0; i < width; i++) {
    const at = [0, 1, 2, 3].map((k) => (i * 4 + k < inputs ? `x[${i * 4 + k}]` : '0.0'));
    body.push(`let l0_${i} = vec4f(${at.join(', ')}) * ${vec4(scale.slice(i * 4), 1 / 4)};`);
  }
  layers.forEach(({ weights: w, bias }, l) => {
    const outputs = Math.ceil(bias.length / 4);
    for (let o = 0; o < outputs; o++) {
      const terms = Array.from({ length: width * 4 }, (_, i) => {
        const column = vec4(
          [0, 1, 2, 3].map((r) => w[o * 4 + r]?.[i] ?? 0),
          1 / 64,
        );
        return `${column} * l${l}_${i >> 2}.${'xyzw'[i % 4]}`;
      });
      const sum = `${vec4(bias.slice(o * 4), 1 / 64)} + ${terms.join('\n    + ')}`;
      const last = l === layers.length - 1;
      body.push(`let s${l}_${o} = ${last ? sum : `max(${sum}, vec4f(0.0))`};`);
      body.push(`let l${l + 1}_${o} = s${l}_${o} * s${l}_${o};`);
    }
    width = outputs;
    // Never so, but some compilers for Adreno GPUs crash on long code without a branch: https://crbug.com/593056791
    if (l < layers.length - 1) body.push('if (x[0] < -1.0) { return vec2f(0.0); }');
  });
  body.push(`return l${layers.length}_0.xy;`);
  return `fn network(x: array<f32, ${inputs}>) -> vec2f {
  ${body.join('\n  ')}
}`;
}
