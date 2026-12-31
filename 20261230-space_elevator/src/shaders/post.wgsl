// From light to the display: glare, exposure, film response, grain, and one picture dissolving into the next.

struct Look {
  // How much of the held picture still shows, and how far to black the image is.
  held: f32,
  dark: f32,
  bloom: f32,
  grain: f32,
  vignette: f32,
  saturation: f32,
  contrast: f32,
  // Shifts the balance towards warm (above 0) or cool.
  warmth: f32,
  // Enlarges the held picture, so that it does not stand still.
  heldZoom: f32,
}

var<uniform> look: Look;
var scene: texture_2d<f32>;
var bloom: texture_2d<f32>;
var bloomSource: texture_2d<f32>;
var heldPicture: texture_2d<f32>;

@fragment
fn showBackdrop(in: FullscreenVarying) -> @location(0) vec4f {
  return vec4f(textureLoad(scene, vec2i(in.position.xy), 0).rgb, 1.0);
}

fn halve(uv: vec2f) -> vec3f {
  let texel = 1.0 / vec2f(textureDimensions(bloomSource));
  var sum = textureSampleLevel(bloomSource, linearClamp, uv, 0.0).rgb * 4.0;
  for (var i = 0; i < 4; i++) {
    let o = vec2f(select(-1.0, 1.0, (i & 1) == 1), select(-1.0, 1.0, (i & 2) == 2));
    sum += textureSampleLevel(bloomSource, linearClamp, uv + o * texel, 0.0).rgb;
  }
  return sum / 8.0;
}

@fragment
fn bloomSeed(in: FullscreenVarying) -> @location(0) vec4f {
  // The sun is some 10,000 times brighter than anything else, and would drown the image.
  let c = halve(in.uv);
  let peak = max(c.r, max(c.g, c.b));
  return vec4f(c * min(1.0, (60.0 + 14.0 * log2(max(peak, 60.0) / 60.0)) / max(peak, 1e-6)), 1.0);
}

@fragment
fn bloomDown(in: FullscreenVarying) -> @location(0) vec4f { return vec4f(halve(in.uv), 1.0); }

@fragment
fn bloomUp(in: FullscreenVarying) -> @location(0) vec4f {
  let texel = 1.0 / vec2f(textureDimensions(bloomSource));
  var sum = vec3f(0.0);
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let w = f32((2 - abs(x)) * (2 - abs(y))) / 16.0;
      sum += w * textureSampleLevel(bloomSource, linearClamp, in.uv + vec2f(f32(x), f32(y)) * texel, 0.0).rgb;
    }
  }
  return vec4f(sum, 1.0);
}

/// AgX display transform (Troy Sobotka), using Benjamin Wrensch's polynomial fit.
fn agx(color: vec3f) -> vec3f {
  let inset = mat3x3f(
    0.8425, 0.0423, 0.0424,
    0.0784, 0.8785, 0.0784,
    0.0792, 0.0792, 0.8791);
  let outset = mat3x3f(
    1.1969, -0.0529, -0.0530,
    -0.0980, 1.1519, -0.0980,
    -0.0990, -0.0990, 1.1511);
  var x = inset * max(color, vec3f(1e-6));
  x = saturate((log2(x) + 12.474) / 16.5);
  let x2 = x * x;
  let x4 = x2 * x2;
  x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
  x = pow(max(x, vec3f(0.0)), vec3f(look.contrast));
  x = mix(vec3f(luminance(x)), x, look.saturation);
  return outset * x;
}

struct PresentVarying {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
  // Where the sun is, in heights of the image from its middle, and its light as far as nothing hides it.
  @location(1) @interpolate(flat) sunAt: vec2f,
  @location(2) @interpolate(flat) sunShine: vec3f,
}

@vertex
fn presentVertex(@builtin(vertex_index) i: u32) -> PresentVarying {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var out = PresentVarying(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv, vec2f(0.0), vec3f(0.0));
  let clip = project(frame.sun);
  let ndc = clip.xy / max(clip.w, 1e-6);
  if (clip.w <= 0.0 || any(abs(ndc) > vec2f(1.0))) { return out; }
  let size = vec2f(textureDimensions(scene));
  let middle = (ndc * vec2f(0.5, -0.5) + 0.5) * size;
  let radius = SUN_RADIUS / frame.pixelAngle;
  var sum = vec3f(0.0);
  for (var k = 0; k < 24; k++) {
    let o = sqrt((f32(k) + 0.5) / 24.0) * radius * 0.92;
    let at = vec2i(middle + o * vec2f(cos(f32(k) * 2.4), sin(f32(k) * 2.4)));
    if (any(at < vec2i(0)) || any(at >= vec2i(size))) { continue; }
    let c = textureLoad(scene, at, 0).rgb;
    // Only the disc itself is that bright.
    let peak = max(c.r, max(c.g, c.b));
    sum += c / max(peak, 1.0) * smoothstep(60.0, 1500.0, peak) / 24.0;
  }
  out.sunAt = ndc * vec2f(0.5 * size.x / size.y, -0.5);
  // It rises as the sun moves in from the edge, instead of flaring up once its disc shows.
  out.sunShine = sum * falloff(0.78, 1.0, max(abs(ndc.x), abs(ndc.y)));
  return out;
}

/// What a lens makes of the sun: a veil, a glow, and the star that the blades of its aperture bend.
fn sunGlare(o: vec2f, shine: vec3f) -> vec3f {
  let d = length(o);
  let glow = 1.1 * exp(-d * 40.0) + 0.075 * exp(-d * 12.0) + 0.005 * exp(-d * 3.0);
  let angle = atan2(o.y, o.x) + 0.21;
  // Fourteen rays of seven blades, none quite like the other.
  let ray = pow(abs(cos(angle * 7.0)), 90.0) * (0.65 + 0.35 * sin(angle * 3.0 + 1.3));
  let fine = pow(abs(sin(angle * 43.0 + sin(angle * 9.0) * 2.0)), 6.0) * 0.12;
  let star = (ray * exp(-d * 21.0) + fine * exp(-d * 26.0)) * smoothstep(0.002, 0.02, d);
  // Longer waves bend farther.
  let tint = mix(vec3f(1.0), vec3f(1.12, 0.96, 0.82), saturate(d * 5.0));
  return shine * (glow + star * 0.7) * tint;
}

@fragment
fn present(in: PresentVarying) -> @location(0) vec4f {
  let size = vec2f(textureDimensions(scene));
  let texel = vec2i(in.uv * size);
  var light = textureLoad(scene, clamp(texel, vec2i(0), vec2i(size) - 1), 0).rgb;
  let glare = textureSampleLevel(bloom, linearClamp, in.uv, 0.0).rgb;
  light = mix(light, glare, look.bloom);
  let o = (in.uv - 0.5) * vec2f(size.x / size.y, 1.0);
  if (any(in.sunShine > vec3f(0.0))) { light += sunGlare(o - in.sunAt, in.sunShine) * 2.2; }
  light *= 1.0 - look.vignette * smoothstep(0.25, 1.15, length(o));
  light *= vec3f(1.0 + 0.08 * look.warmth, 1.0, 1.0 - 0.1 * look.warmth);
  var c = saturate(agx(light));
  // The polynomial leaves the display's gamma in.
  let n = vec3f(hash21(in.position.xy + fract(frame.time) * 311.7), hash21(in.position.yx + fract(frame.time) * 173.3 + 40.0), hash21(in.position.xy + fract(frame.time) * 97.1 + 80.0));
  let grain = (n.x + n.y - 1.0) * look.grain * (1.0 - 0.75 * luminance(c)) * smoothstep(0.0, 0.08, luminance(c) + 0.03);
  c = c + grain;
  if (look.held > 0.0) {
    let zoomed = (in.uv - 0.5) / look.heldZoom + 0.5;
    c = mix(c, textureSampleLevel(heldPicture, linearClamp, zoomed, 0.0).rgb, look.held);
  }
  c *= 1.0 - look.dark;
  return vec4f(c + (n - 0.5) / 255.0, 1.0);
}

// How bright the image is, as a histogram that the CPU reads.
var<storage, read_write> histogram: array<atomic<u32>, 64>;

@compute @workgroup_size(8, 8)
fn meter(@builtin(global_invocation_id) id: vec3u) {
  let uv = (vec2f(id.xy) + 0.5) / vec2f(128.0, 80.0);
  let c = textureSampleLevel(bloomSource, linearClamp, uv, 0.0).rgb;
  // Two bins per stop.
  let level = log2(max(luminance(c), 1e-9)) * 2.0 + 40.0;
  // The middle of the picture counts for more.
  let o = uv - 0.5;
  let weight = u32(16.0 * exp(-3.0 * dot(o, o)));
  atomicAdd(&histogram[u32(clamp(level, 0.0, 63.0))], weight);
}
