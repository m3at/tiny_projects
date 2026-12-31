// The average of the backdrop over time, from its own resolution to that of the display.

var backdropColor: texture_2d<f32>;
var backdropDistance: texture_2d<f32>;
var backdropHistory: texture_2d<f32>;

fn squash(c: vec3f) -> vec3f { return c / (1.0 + max(c.r, max(c.g, c.b))); }
fn unsquash(c: vec3f) -> vec3f { return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-4); }

/// Catmull-Rom filtering in five taps, which keeps the history from blurring as it moves.
fn sampleSharply(image: texture_2d<f32>, uv: vec2f) -> vec4f {
  let size = vec2f(textureDimensions(image));
  let p = uv * size;
  let centre = floor(p - 0.5) + 0.5;
  let f = p - centre;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2;
  let a = (centre - 1.0) / size;
  let b = (centre + w2 / w12) / size;
  let c = (centre + 2.0) / size;
  let total = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  return max(vec4f(0.0), (
    textureSampleLevel(image, linearClamp, vec2f(b.x, a.y), 0.0) * w12.x * w0.y +
    textureSampleLevel(image, linearClamp, vec2f(a.x, b.y), 0.0) * w0.x * w12.y +
    textureSampleLevel(image, linearClamp, b, 0.0) * w12.x * w12.y +
    textureSampleLevel(image, linearClamp, vec2f(c.x, b.y), 0.0) * w3.x * w12.y +
    textureSampleLevel(image, linearClamp, vec2f(b.x, c.y), 0.0) * w12.x * w3.y) / total);
}

@fragment
fn accumulate(in: FullscreenVarying) -> @location(0) vec4f {
  // Where this pixel lies on the grid of the new image, whose samples are off centre by the jitter.
  let at = in.uv * frame.size - frame.jitter;
  let middle = vec2i(floor(at));
  let limit = vec2i(frame.size) - 1;
  var current = vec4f(0.0);
  var weights = 0.0;
  var nearest = 0.0;
  var mean = vec4f(0.0);
  var square = vec4f(0.0);
  var spread = 0.0;
  var distance = 1e12;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let texel = clamp(middle + vec2i(x, y), vec2i(0), limit);
      let own = textureLoad(backdropColor, texel, 0);
      let s = vec4f(squash(own.rgb), own.a);
      let o = at - (vec2f(middle + vec2i(x, y)) + 0.5);
      let w = exp(-2.3 * dot(o, o));
      current += s * w;
      weights += w;
      nearest = max(nearest, w);
      // Wider, and fading out as well: limits that jump from one pixel of the backdrop to the next show as blocks.
      let v = exp(-1.4 * dot(o, o));
      mean += s * v;
      square += s * s * v;
      spread += v;
      distance = min(distance, textureLoad(backdropDistance, texel, 0).r);
    }
  }
  current /= weights;
  mean /= spread;
  square /= spread;
  var result = current;
  let previous = previousUv(viewRay(in.uv) * distance);
  if (frame.reset < 1.0 && previous.z > 0.0 && all(previous.xy > vec2f(0.0)) && all(previous.xy < vec2f(1.0))) {
    let old = sampleSharply(backdropHistory, previous.xy);
    let deviation = sqrt(max(square - mean * mean, vec4f(0.0)));
    let history = clamp(vec4f(squash(old.rgb * frame.exposure / frame.prevExposure), old.a),
      mean - 1.4 * deviation, mean + 1.4 * deviation);
    // A sample right at this pixel says more than one from beside it.
    let share = max(0.08 * mix(0.35, 1.0, nearest), frame.reset);
    result = mix(history, current, share);
  }
  return vec4f(unsquash(result.rgb), result.a);
}
