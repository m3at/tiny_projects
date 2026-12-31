// Computes the face of the Earth, one tile of one layer at a time: relief from the skeletons of the ranges, colour
// from climate and height, water from depth, and lamps where people live.

struct Tile {
  // Texels.
  origin: vec2u,
  layer: u32,
  // Texels across the whole map.
  size: f32,
}

var<uniform> tile: Tile;
/// Drawn on the CPU: land, rivers and reefs.
var coastMap: texture_2d<f32>;
/// Regions on the scale of the planet: height of floors and summits, then what lies there.
var heightRegions: texture_2d<f32>;
var groundRegions: texture_2d<f32>;
var wetRegions: texture_2d<f32>;
var climateMap: texture_2d<f32>;
var elevationMap: texture_2d<f32>;
var lampMap: texture_2d<f32>;
var elevationOut: texture_storage_2d<r32float, write>;
var groundOut: texture_storage_2d<rgba8unorm, write>;
var reliefOut: texture_storage_2d<rgba8unorm, write>;

fn texelKm() -> f32 { return LAYERS[tile.layer].z * 2.0 / tile.size; }

fn planeOf(texel: vec2f) -> vec2f {
  let layer = LAYERS[tile.layer];
  let uv = (texel + 0.5) / tile.size * 2.0 - 1.0;
  return layer.xy + vec2f(uv.x, -uv.y) * layer.z;
}

fn regionUv(q: vec2f) -> vec2f { return vec2f(q.x, -q.y) / (2.0 * LAYERS[0].z) + 0.5; }

/// A region map with its edges frayed and softened over about 25 km.
fn regions(map: texture_2d<f32>, q: vec2f, spread: f32) -> vec4f {
  var sum = vec4f(0.0);
  for (var i = 0; i < 12; i++) {
    let r = spread * sqrt((f32(i) + 0.5) / 12.0);
    let a = f32(i) * 2.39996323;
    sum += textureSampleLevel(map, linearClamp, regionUv(q + r * vec2f(cos(a), sin(a))), 0.0);
  }
  return sum / 12.0;
}

/// Mean share of land around a texel, over about `width` kilometres.
fn landAround(texel: vec2f, width: f32) -> f32 {
  return textureSampleLevel(coastMap, linearClamp, (texel + 0.5) / tile.size, max(log2(width / texelKm()), 0.0)).r;
}

/// Ridges that branch, as rain carves them, from 0 to about 1.
fn ridges(p: vec3f, wavelength: f32, footprint: f32) -> f32 {
  var sum = 0.0;
  var amplitude = 0.55;
  var length_ = wavelength;
  var weight = 1.0;
  var q = p;
  for (var i = 0; i < 11; i++) {
    let share = smoothstep(1.4, 2.6, length_ / footprint);
    if (share == 0.0) { break; }
    let n = 1.0 - abs(gradientNoise(q / length_ + f32(i) * 9.7) * 1.5);
    let ridge = sq(max(n, 0.0));
    sum += share * amplitude * ridge * weight + (1.0 - share) * amplitude * 0.42 * weight;
    weight = saturate(ridge * 1.7 + 0.12);
    amplitude *= 0.56;
    length_ *= 0.46;
  }
  return sum;
}

@compute @workgroup_size(8, 8)
fn elevationMain(@builtin(global_invocation_id) id: vec3u) {
  let texel = vec2f(id.xy + tile.origin);
  let q = planeOf(texel);
  let footprint = texelKm();
  let p = sphereFromPlane(q) * SPHERE_KM;
  let fray = fractalVector(p, 160.0, footprint, 6);
  let h = regions(heightRegions, q + fray.xy * 34.0, 26.0) * 8000.0;
  let rise = max(h.g - h.r, 0.0);
  let carved = ridges(p + fray * 45.0, 85.0, footprint);
  let rolling = fractal(p + 99.0, 90.0, footprint, 9);
  // Ranges fall off towards the edge of their region, plains only roll.
  var height = h.r + rise * (carved * 1.45 - 0.12) + (45.0 + 0.09 * h.r) * (rolling * 1.6 + 0.4);
  // Down to the sea.
  let inland = smoothstep(0.5, 1.0, landAround(texel, 6.0)) * 0.35 + 0.65 * smoothstep(0.5, 1.0, landAround(texel, 45.0));
  height = max(height, 4.0) * mix(0.03, 1.0, inland);
  textureStore(elevationOut, id.xy + tile.origin, vec4f(height));
}

fn heightAt(texel: vec2i) -> f32 {
  return textureLoad(elevationMap, clamp(texel, vec2i(0), vec2i(i32(tile.size) - 1)), 0).r;
}

fn climateAt(n: vec3f, fray: vec2f) -> vec4f {
  let latitude = degrees(asin(clamp(-n.z, -1.0, 1.0)));
  let longitude = degrees(atan2(n.x, n.y)) + ANCHOR_LONGITUDE;
  let size = vec2f(textureDimensions(climateMap));
  let at = vec2f(longitude + 20.0, 75.0 - latitude) / 5.0 + fray;
  // Smoother than bilinear.
  let cell = floor(at);
  let f = at - cell;
  let eased = cell + f * f * (3.0 - 2.0 * f);
  let c = textureSampleLevel(climateMap, linearClamp, (eased + 0.5) / size, 0.0);
  return vec4f(c.rgb * c.rgb, c.a * c.a);
}

/// Radiance in units of 1e-6, as eight bits hold it.
fn packLamps(light: f32) -> f32 { return log2(1.0 + light) / 12.0; }

/// How far inside an atoll a place is, in kilometres, up to about five either way.
fn withinAtoll(texel: vec2f) -> f32 {
  let radius = 6.0;
  var sum = 0.0;
  for (var i = 0; i < 64; i++) {
    let r = radius / texelKm() * sqrt((f32(i) + 0.5) / 64.0);
    let a = f32(i) * 2.39996323;
    let at = texel + 0.5 + r * vec2f(cos(a), sin(a));
    sum += textureSampleLevel(coastMap, linearClamp, at / tile.size, max(log2(0.8 / texelKm()), 0.0)).g;
  }
  return (sum / 64.0 - 0.5) * 1.75 * radius;
}

/// Lays an atoll over the colour of the sea: surf, a belt of reefs with sand and islets that passes cut through, a slope
/// down into the lagoon, and rings of coral in there, the faroes.
fn addAtoll(sea: vec3f, texel: vec2f, p: vec3f, footprint: f32) -> vec3f {
  var inside = withinAtoll(texel);
  if (inside < -4.5) { return sea; }
  // The outline wanders, but the lagoon stays open.
  inside += (5.0 * fractal(p + 260.0, 31.0, footprint, 3) + 2.0 * fractal(p + 460.0, 8.0, footprint, 4)) * smoothstep(5.0, 2.0, inside);
  let ragged = fractal(p + 83.0, 2.6, footprint, 6);
  let soft = max(0.12, 0.6 * footprint);

  // Deep blue, and paler where banks rise from the floor.
  let banks = smoothstep(-0.1, 0.45, fractal(p + 700.0, 9.0, footprint, 6) + 0.25 * ragged);
  let lagoon = mix(vec3f(0.0012, 0.0135, 0.04), vec3f(0.002, 0.034, 0.066), banks);
  var water = mix(sea, lagoon, smoothstep(-soft, soft, inside));

  // Bent out of round, and gathered in some parts of the lagoon.
  let q = planeOf(texel) + fractalVector(p + 5.0, 3.6, footprint, 4).xz * 1.3;
  let gathered = smoothstep(-0.25, 0.3, fractal(p - 940.0, 24.0, footprint, 3));
  for (var size = 5.2; size > 2.0; size *= 0.56) {
    let cell = floor(q / size);
    for (var i = 0; i < 9; i++) {
      let o = cell + vec2f(f32(i % 3), f32(i / 3)) - 1.0;
      let r = cellRandom(vec3i(vec3f(o, size * 10.0)));
      if (r.z > 0.5 * gathered) { continue; }
      let away = q - (o + 0.2 + 0.6 * r.xy) * size;
      let radius = size * mix(0.08, 0.34, sq(fract(r.z * 17.3)));
      let d = length(away * vec2f(1.15, 0.9)) - radius;
      let here = smoothstep(1.6, 2.8, inside);
      let rim = exp(-sq(d / max(0.17, 0.5 * footprint))) * min(1.0, 0.34 / footprint);
      water = mix(water, vec3f(0.012, 0.13, 0.17), here * 0.75 * smoothstep(soft, -soft, d));
      water = mix(water, vec3f(0.14, 0.6, 0.56), here * rim * saturate(0.8 + 1.3 * ragged));
    }
  }

  let passes = smoothstep(-0.16, -0.04, fractal(p + 910.0, 11.0, footprint, 3));
  let width = passes * max(1.7 + 2.6 * fractal(p - 77.0, 17.0, footprint, 4), 0.6);
  let slope = exp(-max(inside - width, 0.0) / 0.6) * smoothstep(-soft, soft, inside);
  water = mix(water, vec3f(0.022, 0.3, 0.35), slope * mix(0.25, 0.95, passes));
  let belt = passes * smoothstep(-soft, soft, inside) * smoothstep(soft + 0.35, -soft, inside - width);
  // Sand gathers on the lee side of the reef, and coral grows towards the open sea.
  let sand = smoothstep(-0.05, 0.4, ragged + 0.6 * (inside / max(width, 0.3) - 0.45));
  var flat_ = mix(vec3f(0.08, 0.5, 0.49), vec3f(0.52, 0.78, 0.66), sand);
  flat_ = mix(flat_, vec3f(0.07, 0.17, 0.12), 0.6 * smoothstep(0.12, 0.35, fractal(p + 47.0, 1.7, footprint, 4)) * (1.0 - sand));
  water = mix(water, flat_, belt);
  let surf = passes * exp(-sq((inside - 0.05) / max(0.13, 0.5 * footprint))) * min(1.0, 0.26 / footprint);
  water = mix(water, vec3f(0.75, 0.8, 0.8), surf * smoothstep(-0.3, 0.1, ragged));
  let islet = belt * smoothstep(0.16, 0.3, fractal(p + 333.0, 5.5, footprint, 5)) * smoothstep(0.15, 0.4, inside);
  water = mix(water, vec3f(0.6, 0.57, 0.47), islet);
  return mix(water, vec3f(0.022, 0.045, 0.014), smoothstep(0.35, 0.8, islet));
}

/// Reflectance of water: clear and blue at depth, pale over sand and coral, brown off great rivers.
fn seaAt(texel: vec2f, p: vec3f, footprint: f32, place: vec2f, wide: vec3f, patches: f32, fine: f32, murk: f32) -> vec3f {
  let latitude = place.y;
  let shallow = textureSampleLevel(coastMap, linearClamp, (texel + 0.5) / tile.size, 0.0).b;
  let near = landAround(texel, 14.0);
  let far = landAround(texel, 110.0);
  let blooms = 0.5 + 0.5 * clamp(wide.x * 1.6 + patches, -1.0, 1.0);
  var water = mix(vec3f(0.0008, 0.0038, 0.0125), vec3f(0.0012, 0.0068, 0.0135), blooms);
  water = mix(water, vec3f(0.003, 0.016, 0.024), smoothstep(0.03, 0.45, far) * 0.75);
  // Winds stir up what plankton lives on, off Arabia, Somalia and the west of India, and eddies draw it out.
  let rich = max(max(area(place, vec2f(59.0, 20.0), vec2f(6.0, 5.0)), 0.9 * area(place, vec2f(51.0, 9.5), vec2f(3.0, 6.0))),
    max(area(place, vec2f(69.5, 20.5), vec2f(4.0, 4.0)), 0.8 * area(place, vec2f(74.0, 13.0), vec2f(1.6, 5.0))));
  let eddy = fractal(p + wide * 420.0 + 4400.0, 230.0, footprint, 8);
  water = mix(water, vec3f(0.0028, 0.0125, 0.0125), smoothstep(0.15, 0.9, 0.7 * rich + 1.3 * eddy) * smoothstep(0.02, 0.2, rich));
  water = mix(water, vec3f(0.012, 0.04, 0.042), smoothstep(0.02, 0.35, near) * (1.0 - murk));
  water = mix(water, vec3f(0.075, 0.075, 0.045), murk * smoothstep(-0.3, 0.3, patches + near));
  if (abs(latitude) > 58.0 && latitude > 0.0) { water = mix(water, vec3f(0.55, 0.6, 0.65), smoothstep(66.0, 71.0, latitude + 9.0 * patches) * 0.9); }
  if (latitude < 0.0) {
    // Pack ice around Antarctica.
    let pack = smoothstep(61.0, 68.0, -latitude + 9.0 * wide.x + 5.0 * patches);
    water = mix(water, vec3f(0.6, 0.64, 0.68), pack * smoothstep(-0.35, 0.1, fine + 0.5 * patches + pack - 0.6));
  }
  water = addAtoll(water, texel, p, footprint);
  let reef = smoothstep(0.36, 0.6, shallow * (1.0 + 1.3 * fractal(p + 83.0, 5.0, footprint, 7)));
  water = mix(water, vec3f(0.12, 0.45, 0.42), reef);
  return water;
}

/// Longitude and latitude in degrees of the floor of the Rift Valley, from Tanzania to the Danakil.
const RIFT = array(vec2f(35.7, -5.0), vec2f(36.2, -1.0), vec2f(36.0, 3.5), vec2f(38.2, 7.0), vec2f(40.3, 10.0), vec2f(41.2, 13.5));

/// Distance to that floor, in degrees.
fn riftAt(place: vec2f) -> f32 {
  var points = RIFT;
  var near = 99.0;
  for (var i = 0; i < 5; i++) {
    let along = points[i + 1] - points[i];
    let o = place - points[i];
    near = min(near, length(o - along * saturate(dot(o, along) / dot(along, along))));
  }
  return near;
}

/// 1 in the middle of an ellipse in degrees, falling off around it.
fn area(place: vec2f, centre: vec2f, extent: vec2f) -> f32 {
  let o = (place - centre) / extent;
  return exp(-dot(o, o));
}

/// Mean height within about 40 km.
fn heightAround(texel: vec2i) -> f32 {
  var sum = 0.0;
  for (var i = 0; i < 24; i++) {
    let r = 40.0 / texelKm() * sqrt((f32(i) + 0.5) / 24.0);
    let a = f32(i) * 2.39996323;
    sum += heightAt(texel + vec2i(round(r * vec2f(cos(a), sin(a)))));
  }
  return sum / 24.0;
}

@compute @workgroup_size(8, 8)
fn groundMain(@builtin(global_invocation_id) id: vec3u) {
  let at = id.xy + tile.origin;
  let texel = vec2f(at);
  let q = planeOf(texel);
  let footprint = texelKm();
  let n = sphereFromPlane(q);
  let p = n * SPHERE_KM;
  let coast = textureLoad(coastMap, at, 0);
  let wide = fractalVector(p + 55.0, 520.0, footprint, 7);
  let patches = fractal(p - 210.0, 130.0, footprint, 9);
  let fine = fractal(p + 400.0, 24.0, footprint, 8);
  let latitude = degrees(asin(clamp(-n.z, -1.0, 1.0)));
  let place = vec2f(degrees(atan2(n.x, n.y)) + ANCHOR_LONGITUDE, latitude);

  // Relief, exaggerated a little where one texel covers whole mountains.
  let height = heightAt(vec2i(at));
  let span = footprint * 1000.0;
  var slope = vec2f(heightAt(vec2i(at) + vec2i(1, 0)) - heightAt(vec2i(at) - vec2i(1, 0)),
    heightAt(vec2i(at) - vec2i(0, 1)) - heightAt(vec2i(at) + vec2i(0, 1))) / (2.0 * span);
  let around = (heightAt(vec2i(at) + vec2i(3, 0)) + heightAt(vec2i(at) - vec2i(3, 0)) + heightAt(vec2i(at) + vec2i(0, 3)) + heightAt(vec2i(at) - vec2i(0, 3))) * 0.25;
  let hollow = clamp((around - height) / (span * 0.5 + 200.0), -1.0, 1.0);

  let climate = climateAt(n, wide.xy * 0.55 + vec2f(patches, fine) * 0.12);
  var ground = climate.rgb;
  var green = climate.a;
  let fray = wide.xy * 95.0 + vec2f(patches, fine) * 45.0;
  let kinds = regions(groundRegions, q + fray, 48.0);
  let wet = regions(wetRegions, q + fray, 32.0);
  let dry = 1.0 - smoothstep(0.02, 0.3, green);

  // Sand lies in sheets and seas, with rock swept bare between.
  let marbled = fractal(p * vec3f(1.0, 0.8, 1.6) + wide * 170.0 + 640.0, 260.0, footprint, 9);
  let sweep = smoothstep(-0.32, 0.34, marbled + 0.5 * patches + 0.25 * fine);
  let sand = mix(vec3f(0.36, 0.25, 0.15), vec3f(0.52, 0.375, 0.225), sweep);
  ground = mix(ground, sand, kinds.r * mix(0.45, 0.95, dry));
  let stone = mix(vec3f(0.115, 0.088, 0.066), vec3f(0.24, 0.175, 0.12), sweep);
  ground = mix(ground, stone, kinds.g * 0.8);
  ground = mix(ground, mix(vec3f(0.19, 0.1, 0.055), vec3f(0.31, 0.175, 0.1), sweep), wet.g * 0.7);
  ground = mix(ground, vec3f(0.5, 0.46, 0.4) * mix(0.55, 1.0, sweep), wet.b * 0.7);
  let bare = dry * (1.0 - 0.7 * kinds.r);
  // Dunes of the Empty Quarter, orange, in long rows with pale floors between.
  let quarter = smoothstep(0.35, 0.7, area(place, vec2f(50.5, 20.3), vec2f(5.2, 2.4)) + 0.25 * patches);
  let rows = ridges(vec3f((p.x + p.z) * 0.12, p.y * 0.12, p.z - p.x * 0.45) + wide * 40.0, 46.0, footprint);
  ground = mix(ground, mix(vec3f(0.52, 0.39, 0.25), vec3f(0.47, 0.26, 0.12), smoothstep(0.2, 0.6, rows)), 0.8 * quarter);
  // Black soil on the lavas of the Deccan.
  let lava = smoothstep(0.3, 0.75, area(place, vec2f(76.0, 19.3), vec2f(4.0, 3.6)) + 0.5 * patches + 0.3 * fine);
  ground = mix(ground, vec3f(0.085, 0.066, 0.046) * exp2(1.2 * fine), 0.65 * lava);
  // Dry valleys and lava fields.
  let wadis = ridges(p + wide * 60.0 + 1200.0, 170.0, footprint);
  ground *= mix(1.0, mix(1.07, 0.84, smoothstep(0.3, 0.9, wadis)), bare * smoothstep(8.0, 1.0, footprint));
  ground = mix(ground, ground * vec3f(0.62, 0.6, 0.6), bare * smoothstep(0.1, 0.45, marbled + 0.4 * patches));
  ground *= exp2((0.8 * patches + 0.6 * fine + 0.7 * wide.y) * mix(0.5, 0.7, dry));
  // Woods and open land.
  let woods = smoothstep(-0.12, 0.25, patches - 0.6 * fine + 0.6 * (green - 0.5) + 0.8 * clamp(length(slope) * 6.0, 0.0, 0.5));
  ground = mix(ground, ground * mix(vec3f(1.35, 1.22, 1.15), vec3f(0.5, 0.62, 0.52), woods), smoothstep(0.15, 0.5, green) * (1.0 - 0.6 * sq(green)));

  let mosaic = 0.75 + 0.5 * cellRandom(vec3i(floor(p / max(footprint * 1.5, 1.2)))).x;
  let fields = mix(vec3f(0.095, 0.09, 0.042), vec3f(0.038, 0.062, 0.022), smoothstep(-0.2, 0.3, fine + 0.4 * patches)) * mosaic;
  ground = mix(ground, fields, kinds.b * 0.8);
  ground = mix(ground, vec3f(0.022, 0.034, 0.018), wet.r * 0.85);
  green = max(green, max(kinds.b, wet.r) * 0.7);

  // Water makes the desert bloom along its rivers.
  let river = textureSampleLevel(coastMap, linearClamp, (texel + 0.5) / tile.size, max(log2(9.0 / footprint), 0.0)).g;
  let bank = saturate(river * max(9.0 / footprint, 1.0) * 0.5);
  ground = mix(ground, vec3f(0.035, 0.055, 0.022), bank * mix(0.25, 0.8, dry));
  ground = mix(ground, vec3f(0.03, 0.04, 0.035), saturate(coast.g * min(1.6 / footprint, 1.0)) * 0.8);

  // The Rift Valley: a dry floor between dark walls, with lakes along it.
  let rift = riftAt(place + 1.4 * wide.xy + 0.5 * vec2f(fine, patches));
  ground = mix(ground, ground * vec3f(0.6, 0.66, 0.66), smoothstep(-0.3, 0.2, patches) * exp(-sq((rift - 0.8) / 0.4)));
  ground = mix(ground, vec3f(0.2, 0.155, 0.1), 0.45 * smoothstep(0.65, 0.2, rift + 0.4 * fine));
  ground = mix(ground, vec3f(0.02, 0.05, 0.045), smoothstep(0.22, 0.12, rift) * smoothstep(0.12, 0.25, fractal(p + 3500.0, 130.0, footprint, 3)));

  // No two regions have the same earth, some redder and some greyer. And as richly as film has it.
  let tinge = clamp(1.3 * fractal(p - 5100.0, 780.0, footprint, 6), -1.0, 1.0);
  ground *= exp2(vec3f(0.2, -0.02, -0.28) * tinge + 0.35 * wide.z);
  ground = max(mix(vec3f(luminance(ground)), ground, 1.22), vec3f(0.004));

  // Heights are barer, valleys darker and greener. It is not single ridges that decide, which would look like contours.
  let broad = heightAround(vec2i(at));
  let raised = mix(height, broad, 0.75);
  let alpine = smoothstep(2700.0, 4600.0, raised + 900.0 * fine + 600.0 * patches - 25.0 * max(abs(latitude) - 25.0, 0.0));
  ground = mix(ground, mix(vec3f(0.2, 0.16, 0.115), vec3f(0.11, 0.092, 0.075), smoothstep(0.02, 0.2, length(slope) + 0.2 * fine)), alpine * 0.8);
  ground *= 1.0 - 0.5 * max(hollow, 0.0) + 0.3 * max(-hollow, 0.0);
  // Lakes of the plateau of Tibet, in basins without a way out.
  let plateau = area(place, vec2f(86.5, 32.3), vec2f(6.5, 3.2)) * smoothstep(4300.0, 4700.0, broad);
  let basin = fractal(p * vec3f(0.6, 0.6, 1.0) + 2750.0, 62.0, footprint, 4);
  let lake = smoothstep(0.27, 0.33, basin + 0.2 * plateau - 0.1) * smoothstep(0.25, 0.5, plateau);
  // Snow.
  let line = 5850.0 - 170.0 * max(latitude - 35.0, 0.0) - 450.0 * smoothstep(88.0, 77.0, place.x) - 75.0 * max(-latitude - 20.0, 0.0);
  let snow = smoothstep(-500.0, 1000.0, raised + 0.3 * (height - broad) - line + 900.0 * fine + 500.0 * patches - 700.0 * hollow);
  ground = mix(ground, vec3f(0.74, 0.77, 0.8), snow * mix(1.0, 0.55, green));
  ground = mix(ground, vec3f(0.018, 0.06, 0.075), lake * (1.0 - snow));
  if (latitude < -60.0) { ground = vec3f(0.76, 0.79, 0.82) * (1.0 + 0.1 * patches); }

  // Small islands are coconut palms within a rim of white sand.
  let islet = 1.0 - smoothstep(0.05, 0.4, landAround(texel, 12.0));
  let beach = smoothstep(0.98, 0.7, landAround(texel, max(0.12, footprint * 1.5)));
  ground = mix(ground, mix(vec3f(0.035, 0.055, 0.02), vec3f(0.55, 0.5, 0.4), beach), islet);

  let land = coast.r;
  let murk = saturate(wet.r * 1.4 + kinds.b * 1.1);
  let colour = mix(seaAt(texel, p, footprint, place, wide, patches, fine, murk), ground, land);
  textureStore(groundOut, at, vec4f(sqrt(saturate(colour)), land));

  // Lamps of towns were drawn before; villages and roads between them are strewn here.
  let lamps = textureLoad(lampMap, at, 0);
  let density = textureSampleLevel(lampMap, linearClamp, (texel + 0.5) / tile.size, max(log2(50.0 / footprint), 0.0));
  let crowd = density.r;
  let cell = max(footprint, 1.1);
  let speck = cellRandom(vec3i(floor(p / cell)) + 5000);
  let villages = step(speck.x, saturate(0.035 * crowd * cell * cell * (1.0 + 2.5 * kinds.b))) * speck.y * speck.y * 60.0 * min(1.0, sq(1.0 / cell)) * smoothstep(0.4, 0.8, land);
  let total = (lamps.r + villages + 0.02 * crowd) * max(smoothstep(0.0, 0.5, land), step(1.2, lamps.g / max(lamps.r, 1e-4)));
  // Half of the range is for lamps on land, from warm to cool, and its end for the green ones of fishermen.
  let mean = (lamps.g + villages * speck.z) / max(lamps.r + villages, 1e-4);
  let hue = select(min(mean, 1.0) * 0.6, 1.0, mean > 1.2);
  // Slopes on land. On water, how rough the wind makes it: in patches and streaks, with slicks where currents meet.
  let swirl = fractalVector(p + 1900.0, 330.0, footprint, 7);
  let gusts = 0.5 + 0.75 * fractal(p + wide * 260.0 + swirl * 120.0, 420.0, footprint, 9);
  let slick = 0.5 + 0.9 * fractal(p * vec3f(1.0, 1.0, 2.2) + swirl * 60.0 - 640.0, 70.0, footprint, 8);
  let rough = saturate(vec2f(gusts, max(slick, 0.0)));
  // Where a texel is wider than the mountains, their slopes are lost, and are made up for.
  slope *= mix(1.0, 3.0, smoothstep(1.2, 6.0, footprint));
  let relief = saturate(slope * 1.2 / (1.0 + abs(slope)) * 0.5 + 0.5);
  textureStore(reliefOut, at, vec4f(select(rough, relief, land > 0.5), packLamps(total), saturate(hue)));
}

// Halving, for the smaller images of a layer.
var mipFrom: texture_2d<f32>;
var mipOut: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn halveMain(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2f(textureDimensions(mipOut));
  textureStore(mipOut, id.xy, textureSampleLevel(mipFrom, linearClamp, (vec2f(id.xy) + 0.5) / size, 0.0));
}

/// The same for square roots of light, and for lamps, whose average is that of the light and not of its logarithm.
@compute @workgroup_size(8, 8)
fn halveLightMain(@builtin(global_invocation_id) id: vec3u) {
  var sum = vec4f(0.0);
  for (var i = 0; i < 4; i++) {
    let s = textureLoad(mipFrom, vec2i(id.xy) * 2 + vec2i(i & 1, i >> 1u), 0);
    if (tile.layer == 1u) {
      sum += vec4f(s.rg, exp2(s.b * 12.0) - 1.0, s.a);
    } else {
      sum += vec4f(s.rgb * s.rgb, s.a);
    }
  }
  sum *= 0.25;
  if (tile.layer == 1u) {
    textureStore(mipOut, id.xy, vec4f(sum.rg, packLamps(sum.b), sum.a));
  } else {
    textureStore(mipOut, id.xy, vec4f(sqrt(sum.rgb), sum.a));
  }
}

// Lamps, drawn additively: towns as discs and roads as lines. In r light, in units of 1e-6, in g that of cool lamps.
var<storage, read> lampList: array<vec4f>;

struct LampVarying {
  @builtin(position) position: vec4f,
  @location(0) offset: vec2f,
  @location(1) place: vec2f,
  @location(2) @interpolate(flat) light: vec2f,
  @location(3) @interpolate(flat) radius: f32,
}

fn mapClip(q: vec2f) -> vec4f {
  let layer = LAYERS[tile.layer];
  return vec4f((q - layer.xy) / layer.z, 0.0, 1.0);
}

/// Position and radius of a town, then its light and the share of cool lamps.
@vertex
fn townVertex(@builtin(vertex_index) i: u32, @builtin(instance_index) index: u32) -> LampVarying {
  let a = lampList[index * 2u];
  let b = lampList[index * 2u + 1u];
  let corner = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
  // No smaller than a texel, and dimmer for it.
  let radius = max(a.z, 0.6 * texelKm());
  let offset = corner * radius * 5.0;
  return LampVarying(mapClip(a.xy + offset), offset, a.xy + offset, vec2f(b.x * sq(a.z / radius), b.y), radius);
}

@fragment
fn townFragment(in: LampVarying) -> @location(0) vec4f {
  let p = sphereFromPlane(in.place) * SPHERE_KM;
  let footprint = texelKm();
  // Towns grow in arms along roads and valleys.
  let arms = fractal(p, in.radius * 2.6, footprint, 6);
  let d = length(in.offset) / in.radius * exp2(-2.2 * arms);
  let blocks = exp2(3.2 * fractal(p + 70.0, 5.0, footprint, 5));
  let glow = exp(-d * d * 1.6) + 0.22 * exp(-d * 1.7);
  let light = in.light.x * glow * blocks * smoothstep(5.0, 3.0, length(in.offset) / in.radius);
  return vec4f(light, light * in.light.y, 0.0, 0.0);
}

/// Both ends of a piece of road, then its light and the share of cool lamps.
@vertex
fn roadVertex(@builtin(vertex_index) i: u32, @builtin(instance_index) index: u32) -> LampVarying {
  let a = lampList[index * 2u];
  let b = lampList[index * 2u + 1u];
  let along = normalize(a.zw - a.xy + 1e-5);
  let width = max(0.35, 0.6 * texelKm());
  let side = (f32(i & 1u) * 2.0 - 1.0) * 2.0 * width;
  let q = mix(a.xy, a.zw, f32(i >> 1u)) + vec2f(-along.y, along.x) * side;
  return LampVarying(mapClip(q), vec2f(side, 0.0), q, vec2f(b.x * 0.35 / width, b.y), width);
}

@fragment
fn roadFragment(in: LampVarying) -> @location(0) vec4f {
  let p = sphereFromPlane(in.place) * SPHERE_KM;
  let stretches = saturate(0.45 + 2.2 * fractal(p + 21.0, 14.0, texelKm(), 5));
  let light = in.light.x * exp(-sq(in.offset.x / in.radius)) * stretches * stretches;
  return vec4f(light, light * in.light.y, 0.0, 0.0);
}

@fragment
fn halveLamps(in: FullscreenVarying) -> @location(0) vec4f {
  return textureSampleLevel(lampMap, linearClamp, in.uv, 0.0);
}
