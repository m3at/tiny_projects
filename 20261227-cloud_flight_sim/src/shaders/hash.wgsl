fn hash22(p: vec2i, seed: i32) -> vec4f {
  return vec4f(scramble(vec4u(vec2u(p), u32(seed), u32(p.x) ^ 0x9e3779b9u))) / 16777216.0;
}

fn valueNoise(p: vec2f, seed: i32) -> f32 {
  let i = vec2i(floor(p));
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash22(i, seed).x, hash22(i + vec2i(1, 0), seed).x, u.x),
    mix(hash22(i + vec2i(0, 1), seed).x, hash22(i + vec2i(1, 1), seed).x, u.x), u.y);
}
