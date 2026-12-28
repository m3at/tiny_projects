// Temporal upscaling of the cloud buffer: accumulates jittered low-resolution frames into a
// full-resolution history, reprojected by cloud distance and wind.

@group(0) @binding(40) var surfaceDistance: texture_2d<f32>;
@group(0) @binding(42) var cloudColor: texture_2d<f32>;
@group(0) @binding(43) var cloudDistance: texture_2d<f32>;
@group(0) @binding(44) var cloudHistory: texture_2d<f32>;

@fragment
fn resolveClouds(in: FullscreenVarying) -> CloudLayer {
  let position = in.uv * frame.cloudSize - 0.5 - frame.cloudJitter;
  let base = vec2i(round(position));
  let limit = vec2i(frame.cloudSize) - 1;

  var current = vec4f(0.0);
  var total = 0.0;
  var mean = vec4f(0.0);
  var square = vec4f(0.0);
  var closest = CLOUD_RANGE;
  var confidence = 0.0;
  var clearest = 0.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let texel = base + vec2i(x, y);
      let at = clamp(texel, vec2i(0), limit);
      let s = textureLoad(cloudColor, at, 0);
      let offset = vec2f(texel) - position;
      let w = exp(-2.6 * dot(offset, offset));
      confidence = max(confidence, w);
      current += s * w;
      total += w;
      mean += s;
      square += s * s;
      clearest = max(clearest, s.a);
      if (s.a < 0.98) { closest = min(closest, textureLoad(cloudDistance, at, 0).r); }
    }
  }
  if (closest == CLOUD_RANGE) { return CloudLayer(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(CLOUD_RANGE)); }
  // Samples that saw no cloud because land hides it there say nothing about the clouds beside the land.
  let mixed = clearest >= 0.98 && textureLoad(surfaceDistance, vec2i(in.position.xy), 0).r > 0.9 * closest;
  var samples = 9.0;
  for (var i = 0; i < 9 && mixed; i++) {
    let texel = base + vec2i(i % 3, i / 3) - 1;
    let at = clamp(texel, vec2i(0), limit);
    let s = textureLoad(cloudColor, at, 0);
    if (s.a < 0.98) { continue; }
    let seen = (vec2f(at) + 0.5 + frame.cloudJitter) / frame.cloudSize;
    let surface = textureLoad(surfaceDistance, vec2u(clamp(seen, vec2f(0.0), vec2f(0.9999)) * frame.size), 0).r;
    if (surface > 0.9 * closest) { continue; }
    let offset = vec2f(texel) - position;
    let w = exp(-2.6 * dot(offset, offset));
    current -= s * w;
    total -= w;
    mean -= s;
    square -= s * s;
    samples -= 1.0;
  }
  current /= max(total, 1e-6);
  mean /= samples;
  let deviation = sqrt(max(square / samples - mean * mean, vec4f(0.0)));

  let p = viewRay(in.uv) * closest;
  let previous = previousUv(p, cloudDrift(p));
  if (frame.reset == 1.0 || previous.z <= 0.0 || any(previous.xy < vec2f(0.0)) || any(previous.xy > vec2f(1.0))) {
    return CloudLayer(current, vec4f(closest));
  }
  var history = max(sampleSharply(cloudHistory, previous.xy), vec4f(0.0));
  let clipped = clamp(history, mean - deviation * 1.5, mean + deviation * 1.5);
  history = mix(clipped, history, 0.1);
  // The first images after a cut count alike, which leaves the least noise in a picture that stands still.
  let share = select(mix(0.035, 0.14, confidence * confidence), frame.reset, frame.reset > 0.035);
  // A flash lasts too few frames to average over many.
  let blend = max(share, 0.6 * min(frame.flash.w * 5.0, 1.0));
  return CloudLayer(mix(history, current, blend), vec4f(closest));
}
