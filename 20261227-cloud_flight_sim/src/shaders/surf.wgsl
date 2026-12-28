// Foam, breakers and what else happens where the sea meets the land.

const SAND = vec3f(0.62, 0.54, 0.4);
// How much of its albedo sand keeps when wet.
const WET = 0.55;
// Breakers arrive this often, in radians per second.
const SURF_RATE = 0.75;

/// Net of foam that covers about `amount` of the water, for a position that wraps with the camera.
/// Thinning foam breaks up into strands, then into flecks.
fn lace(world: vec2f, amount: f32, footprint: f32) -> f32 {
  if (amount <= 0.01) { return 0.0; }
  let turned = turnedGrid(world);
  let slow = frame.time * 0.012;
  let coarse = textureSampleLevel(detailTile, linearRepeat, vec3f(turned / 256.0, slow), log2(max(footprint * 2.5, 1.0)));
  let fine = textureSampleLevel(detailTile, linearRepeat, vec3f(world / 8.0, 0.4 - slow), log2(max(footprint * 16.0, 1.0)));
  // Billows are domes, and foam gathers in the creases between them.
  let crease = 1.18 - 0.55 * coarse.r - 0.8 * fine.r;
  let soft = 0.07 + 0.27 * smoothstep(0.1, 1.5, footprint);
  let edge = 0.8 - 0.66 * amount;
  return smoothstep(edge - soft, edge + soft, crease) * min(amount * 3.0, 1.0) *
    mix(0.35, 1.0, smoothstep(edge, edge + 0.45, crease));
}

/// The same up close, where strands and bubbles show, for a position in metres that may be drawn out along the
/// way that the water was thrown. What is `churned`, from 0 to 1, is a finer net with thinner edges.
fn froth(at: vec2f, world: vec2f, amount: f32, footprint: f32, churned: f32) -> f32 {
  if (amount <= 0.01) { return 0.0; }
  let wide = textureSampleLevel(detailTile, linearRepeat, vec3f(at / 17.0, 0.1 + frame.time * 0.006), log2(max(footprint * 7.5, 1.0)));
  let web = textureSampleLevel(detailTile, linearRepeat, vec3f(at.yx / 5.3, 0.6 - frame.time * 0.02), log2(max(footprint * 24.0, 1.0)));
  let bubbles = textureSampleLevel(detailTile, linearRepeat, vec3f(world / (1.0 + churned), 0.3), log2(max(footprint * 128.0 / (1.0 + churned), 1.0)));
  let strands = dot(vec4f(wide.g, web.g, 1.0 - bubbles.r, wide.b - 0.5), mix(vec4f(0.42, 0.4, 0.3, 0.25), vec4f(0.25, 0.5, 0.55, 0.25), churned)) - 0.055 * churned;
  let edge = mix(1.02 - 0.75 * amount, 0.94 - 0.55 * amount, churned);
  let soft = 0.05 + 0.2 * smoothstep(0.05, 0.6, footprint);
  return smoothstep(edge - soft, edge + soft + 0.12 + 0.08 * churned, strands) * min(amount * 4.0, 1.0) *
    mix(0.45 - 0.15 * churned, 1.0, smoothstep(edge, edge + 0.6 + 0.1 * churned, strands));
}

struct Breaker {
  // Share of the water that the foam covers.
  foam: f32,
  // Steepness of the wave towards the shore.
  slope: f32,
}

/// Slow variation along the shore, which keeps breakers from being copies of the depth contours.
fn surfWander(world: vec2f) -> vec2f {
  return textureSampleLevel(shapeTile, linearRepeat, vec3f(world / 1024.0, 0.7), 0.0).ga * 7.0;
}

/// Waves that slow down and close up as it gets shallow, then break and leave foam behind.
fn breaker(depth: f32, wander: vec2f, footprint: f32) -> Breaker {
  let phase = (frame.time * SURF_RATE + 17.0 * sqrt(depth) + wander.x) / (2.0 * PI);
  // Time since the last crest came through, as a share of the period.
  let since = fract(phase);
  // The next one builds up over the last second before it, as on flat ground it arrives everywhere at once.
  let rising = smoothstep(0.86, 1.0, since);
  let strengths = 0.55 + 0.45 * sin((floor(phase) + vec2f(0.0, 1.0)) * 2.4 + wander.y * 3.0);
  let strength = mix(strengths.x, strengths.y, rising);
  let resolved = falloff(4.0, 25.0, footprint);
  let breaking = falloff(0.9, 1.5 + 1.6 * strength, depth) * (0.35 + 0.65 * strength);
  let trailing = max(exp(-3.2 * since), rising) + 0.25 * falloff(0.0, 0.6, depth);
  let foam = breaking * mix(0.33, trailing, resolved);
  let front = smoothstep(0.8, 0.96, since) - 0.6 * smoothstep(0.96, 1.0, since) + falloff(0.0, 0.12, since) * 0.4;
  return Breaker(foam, 0.32 * front * resolved * falloff(1.0, 4.0, depth) * strength);
}

/// Height up to which the last wave runs up the beach.
fn runUp(wander: vec2f) -> f32 {
  let phase = frame.time * SURF_RATE + wander.x;
  return 0.42 + 0.3 * sin(phase - 0.6 + 0.4 * sin(phase)) + 0.05 * sin(wander.y * 9.0);
}

/// Sunlight focused on the sea floor by the waves above, 1 on average.
fn caustics(world: vec2f, depth: f32, footprint: f32) -> f32 {
  let strength = smoothstep(0.1, 1.0, depth) * falloff(4.0, 12.0, depth) * falloff(0.15, 1.2, footprint);
  if (strength <= 0.0) { return 1.0; }
  let turned = turnedGrid(world);
  let mip = log2(max(footprint * 5.0, 1.0));
  let t = frame.time * 0.03;
  let a = textureSampleLevel(detailTile, linearRepeat, vec3f(world / 32.0 + vec2f(t, -t * 0.6), t * 1.7), mip).g;
  let b = textureSampleLevel(detailTile, linearRepeat, vec3f(turned / 128.0 - vec2f(t, t * 0.4), 0.5 - t * 1.3), mip).g;
  let line = sq(sq(min(a, b)));
  return mix(1.0, 0.55 + 3.2 * line * line, strength);
}

/// `color` behind the sunlit spray that drifts away from where falling water lands, `near` as in
/// terrainCover.
fn behindMist(color: vec3f, p: vec3f, near: f32, sunlight: vec3f) -> vec3f {
  let mist = max(1.0 - 2.0 * near, 0.0);
  if (mist == 0.0) { return color; }
  let at = vec3f(p.x + frame.worldCamera.x, altitudeAt(p) - 1.5 * frame.time, p.z + frame.worldCamera.y);
  let billows = textureSampleLevel(detailTile, linearRepeat, at / 256.0, 2.0).b;
  return mix(color, 0.8 * (sunlight / (4.0 * PI) + ambient.sky), min(mist * (0.35 + 0.9 * billows), 0.75));
}
