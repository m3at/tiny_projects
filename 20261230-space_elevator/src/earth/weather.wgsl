// Reading the maps of weather_bake.wgsl. Lengths in kilometres, places on the plane of the maps.

var weatherMap: texture_2d_array<f32>;
/// What the weather turns into, and how far it has, for when days pass within seconds.
var weatherNext: texture_2d_array<f32>;
var<uniform> weatherChange: vec4f;
/// The clouds of the last layer, which stay as they are. In a it has how far around there are none, see
/// `clearAt`.
var weatherNear: texture_2d<f32>;

fn weatherIn(layer: i32, q: vec2f, footprint: f32) -> vec4f {
  let l = WEATHER_LAYERS[layer];
  let uv = vec2f(q.x - l.x, l.y - q.y) / (2.0 * l.z) + 0.5;
  let lod = log2(max(footprint * f32(textureDimensions(weatherNear).x) / (2.0 * l.z), 1.0));
  if (layer == WEATHER_LAYERS_COUNT - 1) { return vec4f(textureSampleLevel(weatherNear, linearClamp, uv, lod).rgb, 0.0); }
  let now = textureSampleLevel(weatherMap, linearClamp, uv, layer, lod);
  if (weatherChange.x == 0.0) { return now; }
  return mix(now, textureSampleLevel(weatherNext, linearClamp, uv, layer, lod), weatherChange.x);
}

/// Kilometres around a place without clouds, or without any that reach above CLEAR_ABOVE, as far as is known for sure.
fn clearAt(q: vec2f, high: bool) -> f32 {
  let l = WEATHER_LAYERS[WEATHER_LAYERS_COUNT - 1];
  let o = vec2f(q.x - l.x, l.y - q.y);
  // Where the next layer begins to mix in, nothing is.
  let known = 0.8 * l.z - max(abs(o.x), abs(o.y));
  if (known <= 0.0) { return 0.0; }
  let size = f32(textureDimensions(weatherNear).x);
  let packed = u32(textureLoad(weatherNear, vec2i((o / (2.0 * l.z) + 0.5) * size), 0).a * 255.0 + 0.5);
  // In steps of half a power of two, from 0.
  let steps = select(packed >> 4u, packed & 15u, high);
  return select(min(exp2(0.5 * f32(steps)), known), 0.0, steps == 0u);
}

/// How much there is of small clouds. By night they fade out of the view from orbit, where they would be but dirt on
/// the sea.
var<private> smallClouds: f32 = 1.0;

fn thinOut(w: vec4f, share: f32) -> vec4f {
  if (share == 1.0) { return w; }
  return vec4f(w.r * share, w.g * mix(smoothstep(0.16, 0.36, w.g), 1.0, share), w.b, w.a);
}

/// The weather at a place, from the finest layer that has it.
fn weatherAt(q: vec2f, footprint: f32) -> vec4f {
  var layer = WEATHER_LAYERS_COUNT - 1;
  var edge = 0.0;
  for (; layer > 0; layer--) {
    let o = abs(q - WEATHER_LAYERS[layer].xy) / WEATHER_LAYERS[layer].z;
    edge = max(o.x, o.y);
    if (edge < 0.98) { break; }
  }
  let w = weatherIn(layer, q, footprint);
  if (layer == 0 || edge < 0.8) { return thinOut(w, smallClouds); }
  return thinOut(mix(w, weatherIn(layer - 1, q, footprint), smoothstep(0.8, 0.98, edge)), smallClouds);
}
