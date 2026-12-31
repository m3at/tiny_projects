// The small heaps of cloud that dot the sea by the thousand, as they look from far away: too small there for the
// steps of a march to meet them, but still sharp, with a lit side and a shadow on the water. Each is a dome on a plane
// at 1 km. clouds.wgsl marches through those that are nearer. Lengths in kilometres.
//
// They come in three kinds, the larger the rarer: clusters up to 10 km wide, single heaps, and specks that only make a
// texture, in streets along the wind or around the edges of cells.

const FLEECE_KM = 1.0;

/// What they are like over some kilometres: how much of the sky each kind covers.
struct Fleece { clusters: f32, heaps: f32, specks: f32 }

/// How far these domes take the place of the volumes, for a camera above the air and by day, up to where they are
/// smaller than a pixel.
fn fleeceShare(distance: f32, sunCosine: f32) -> f32 {
  let near = lowOrbit();
  let day = smoothstep(-0.05 * near, mix(0.08, -0.015, near), sunCosine);
  return smoothstep(55.0, 110.0, distance) * falloff(5000.0, 11000.0, distance) * smoothstep(2.2e4, 3.8e4, frame.altitude) * day *
    f32(frame.panorama < 0.5);
}

/// 1 where the camera is close enough to see them catch the first sun; from far out the maps of the weather do that.
fn lowOrbit() -> f32 { return falloff(2e5, 6e5, frame.altitude); }

/// How much there may be, which the maps of the weather know. Around the anchor there are always some.
fn fleeceCover(q: vec2f, footprint: f32) -> f32 {
  let w = weatherAt(q, footprint);
  return (3.4 * w.r + 0.4 * exp(-dot(q, q) / 1e6)) * (1.0 - w.a);
}

/// `dawn` is 1 just after sunrise, when they stand in long rows, with less bare sea between.
fn fleeceAt(q: vec2f, cover: f32, dawn: f32, footprint: f32) -> Fleece {
  // Rolls of air along the trade wind line them up; between, they stand in groups, with bare sea around.
  let groups = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q, 40.0) / 330.0, noiseLevel(330.0, footprint));
  let wind = vec2f(dot(q, vec2f(-0.966, 0.259)), dot(q, vec2f(0.259, 0.966))) + (groups.ga - 0.5) * vec2f(20.0, 14.0);
  let lanes = textureSampleLevel(shapeNoise, linearRepeat, vec3f(wind / vec2f(210.0, 39.0), 0.35), noiseLevel(39.0, footprint));
  let clumps = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q.y, 2.0, q.x) / 47.0, noiseLevel(47.0, footprint));
  let gathered = mix(0.45, 0.3, dawn) * groups.g + mix(0.35, 0.5, dawn) * lanes.g + 0.2 * clumps.g;
  let own = cover * sq(smoothstep(0.36 - 0.08 * dawn, 0.7, gathered));
  // Specks keep to other places: thin streets here, the edges of cells there.
  let broad = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q.y, 90.0, q.x) / 570.0, noiseLevel(570.0, footprint));
  let cells = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q + (clumps.ga - 0.5) * 9.0, 9.0) / 110.0, noiseLevel(110.0, footprint) + 1.0);
  let streets = textureSampleLevel(shapeNoise, linearRepeat, vec3f(wind / vec2f(130.0, 17.0), 0.8), noiseLevel(17.0, footprint));
  let pattern = mix(smoothstep(0.5, 0.75, streets.g), smoothstep(0.55, 0.25, cells.b), smoothstep(0.45, 0.58, broad.a));
  let field = smoothstep(0.47, 0.66, broad.g + 0.35 * (groups.a - 0.5));
  return Fleece(min(0.5 * sq(own), 0.4), min(0.6 * own, 0.45), min(cover, 0.7) * (0.5 * field * pattern + 0.3 * own));
}

/// What a noise has to exceed for clouds to cover a share of the sky.
fn barFor(cover: f32) -> f32 { return 0.565 + 0.085 * log((1.02 - cover) / max(cover, 1e-3)); }

fn domeOf(q: vec2f, cover: f32, footprint: f32) -> f32 {
  if (cover < 0.003) { return 0.0; }
  let large = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q, 0.0) / 23.0, noiseLevel(23.0, footprint));
  let middle = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q.y, 3.0, q.x) / 9.7, noiseLevel(9.7, footprint));
  let small = textureSampleLevel(detailNoise, linearRepeat, vec3f(q.y, q.x, 0.9) / 5.1, noiseLevel(5.1, footprint));
  return max(0.36 * large.r + 0.32 * middle.r + 0.32 * small.r - barFor(cover), 0.0) * 9.0;
}

/// Height of the clouds above their feet, in kilometres.
fn domeAt(q: vec2f, fleece: Fleece, footprint: f32) -> f32 {
  // Where single heaps are too small to be seen, their groups look much the same.
  let far = smoothstep(1.0, 2.4, footprint);
  let clusters = 2.6 * domeOf(q / 3.7 + 31.0, fleece.clusters + 0.8 * far * fleece.heaps, footprint / 3.7);
  if (far == 1.0) { return clusters; }
  return max(clusters, (1.0 - far) * domeOf(q, fleece.heaps, footprint));
}

/// The specks: how much of the sea they hide.
fn specksAt(q: vec2f, cover: f32, footprint: f32) -> f32 {
  if (cover < 0.004) { return 0.0; }
  let a = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q, 6.0) / 7.3, noiseLevel(7.3, 0.5 * footprint));
  let b = textureSampleLevel(detailNoise, linearRepeat, vec3f(q.y, q.x, 0.4) / 3.1, noiseLevel(3.1, 0.5 * footprint));
  let single = smoothstep(0.0, 0.07, 0.6 * a.r + 0.4 * b.r - barFor(cover) + 0.045);
  return mix(single, 0.0, smoothstep(0.7, 1.6, footprint));
}

/// Share of the sun that reaches the water, given the clouds that are `away` towards it.
fn fleeceShade(q: vec2f, fleece: Fleece, away: vec2f, footprint: f32) -> f32 {
  // Under the plane that they stand on, and under what towers above it.
  let low = smoothstep(0.0, 0.25, domeAt(q + away, fleece, footprint));
  let high = smoothstep(1.2, 1.6, domeAt(q + away * 2.3, fleece, footprint));
  return (1.0 - 0.9 * max(low, high)) * (1.0 - 0.7 * specksAt(q + away, fleece.specks, footprint));
}

/// Their light, and in a how much of the sea they hide.
fn fleeceLight(q: vec2f, fleece: Fleece, toSun: vec3f, sun: vec3f, sky: vec3f, dawn: f32, footprint: f32) -> vec4f {
  // Eyes take a low sun for whiter than it is.
  let hue = mix(sun, luminance(sun) * mix(vec3f(1.0), vec3f(1.2, 0.98, 0.6), dawn), 0.55) * (1.0 + 1.4 * dawn);
  let specks = 0.8 * specksAt(q, fleece.specks, footprint);
  let thin = hue * mix(0.3, 0.55, toSun.y) + sky * 0.7;
  let height = domeAt(q, fleece, footprint);
  if (height == 0.0) { return vec4f(thin / PI, specks); }
  // The side that faces the sun, and what a neighbour keeps from it.
  let level = toSun.xz / max(length(toSun.xz), 1e-3);
  let step = max(0.3, footprint);
  let slope = (height - domeAt(q + level * step, fleece, footprint)) / step;
  let facing = saturate((toSun.y + slope * length(toSun.xz)) / sqrt(1.0 + slope * slope));
  // The thicker, the brighter.
  let lit = (0.22 + 0.78 * facing) * mix(0.42, 1.22, smoothstep(0.0, 2.6, height));
  let hides = 1.0 - exp(-4.5 * height);
  return vec4f(mix(thin, hue * lit + sky * 0.7, hides) / PI, max(hides, specks));
}
