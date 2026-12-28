// Compositing, temporal anti-aliasing, bloom and the display transform.

@group(0) @binding(60) var surfaceColor: texture_2d<f32>;
@group(0) @binding(40) var surfaceDistance: texture_2d<f32>;
@group(0) @binding(61) var resolvedClouds: texture_2d<f32>;
@group(0) @binding(62) var resolvedDistance: texture_2d<f32>;
@group(0) @binding(63) var sceneHistory: texture_2d<f32>;
@group(0) @binding(64) var bloomSource: texture_2d<f32>;
@group(0) @binding(65) var scene: texture_2d<f32>;
@group(0) @binding(66) var bloom: texture_2d<f32>;
@group(0) @binding(67) var weatherFront: texture_2d<f32>;
@group(0) @binding(70) var weatherBehind: texture_2d<f32>;
@group(0) @binding(69) var<storage, read> exposureScale: f32;
@group(0) @binding(41) var<storage, read> ambient: Ambient;

fn compress(c: vec3f) -> vec3f { return c / (1.0 + luminance(c)); }
fn expand(c: vec3f) -> vec3f { return c / max(1.0 - luminance(c), 1e-3); }

/// About what the high clouds look like from above, where they hide something bright.
fn highLight(dir: vec3f) -> vec3f {
  let sun = directLight(6000.0);
  return sun * (0.2 * max(abs(frame.light.y), 0.3) + 0.3 * henyeyGreenstein(dot(dir, frame.light), 0.75)) + 0.8 * ambient.sky;
}

const CROSS = array(vec2i(0, 0), vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1));

/// The clouds of a pixel. Resolved from samples around it, they may be from beside what hides them here.
fn cloudsAt(texel: vec2i) -> vec4f {
  let hidden = textureLoad(surfaceDistance, texel, 0).r < 0.9 * textureLoad(resolvedDistance, texel, 0).r;
  return select(textureLoad(resolvedClouds, texel, 0), vec4f(0.0, 0.0, 0.0, 1.0), hidden);
}

/// Lays the clouds over the surface and blends the result into the history.
@fragment
fn accumulate(in: FullscreenVarying) -> @location(0) vec4f {
  let texel = vec2i(in.position.xy);
  let limit = vec2i(frame.size) - 1;
  let dir = viewRay(in.uv);
  let surfaceAt = textureLoad(surfaceDistance, texel, 0).r;
  let cloudAt = textureLoad(resolvedDistance, texel, 0).r;
  let own = cloudsAt(texel);
  let through = own.a;
  var front = textureSampleLevel(weatherFront, linearClamp, in.uv, 0.0);
  var behind = textureSampleLevel(weatherBehind, linearClamp, in.uv, 0.0);
  var optics = vec3f(1.0);
  if (through < 0.97) { optics = cloudOptics(dir, cloudAt, through); }
  let channel = bolt(dir);
  if (channel.a < cloudAt) { front += vec4f(channel.rgb, 0.0); }
  else if (channel.a < surfaceAt) { behind += vec4f(channel.rgb, 0.0); }
  // From above the cumulus, high clouds hide them as they hide the sea.
  var veil = vec3f(0.0);
  if (frame.altitude > CLOUD_CEILING) { veil = highLight(dir); }
  var current = vec3f(0.0);
  var low = vec3f(1e9);
  var high = vec3f(0.0);
  var mean = vec3f(0.0);
  var square = vec3f(0.0);
  for (var i = 0; i < 5; i++) {
    let at = clamp(texel + CROSS[i], vec2i(0), limit);
    var clouds = own;
    if (i > 0) { clouds = cloudsAt(at); }
    let below = textureLoad(surfaceColor, at, 0);
    let surface = below.rgb * behind.a + behind.rgb;
    let cumulus = clouds.rgb * optics * (1.0 - below.a) + (1.0 - clouds.a) * below.a * mix(veil, below.rgb, below.a);
    let s = compress((surface * clouds.a + cumulus) * front.a + front.rgb);
    if (i == 0) { current = s; }
    low = min(low, s);
    high = max(high, s);
    mean += s / 5.0;
    square += s * s / 5.0;
  }
  // Follow whichever layer dominates the pixel; only the clouds drift with the wind.
  let cloudy = through < 0.5;
  let distance = select(min(surfaceAt, 1e6), cloudAt, cloudy);
  let drift = select(vec3f(0.0), cloudDrift(dir * distance), cloudy);
  let previous = previousUv(dir * distance, drift);
  var result = current;
  if (frame.reset < 1.0 && previous.z > 0.0 && all(previous.xy > vec2f(0.0)) && all(previous.xy < vec2f(1.0))) {
    let deviation = sqrt(max(square - mean * mean, vec3f(0.0)));
    let history = sampleSharply(sceneHistory, previous.xy).rgb;
    let clipped = clamp(compress(max(history, vec3f(0.0))), max(low, mean - 1.25 * deviation), min(high, mean + 1.25 * deviation));
    // Edges would lag behind a flash, as dark outlines.
    result = mix(clipped, current, max(max(0.09, frame.reset), 0.45 * min(frame.flash.w * 5.0, 1.0)));
  }
  return vec4f(expand(result), 1.0);
}

@fragment
fn bloomDown(in: FullscreenVarying) -> @location(0) vec4f { return vec4f(halve(in.uv), 1.0); }

/// The first step. Towards the edges of the picture, lights glare less, or all of it would go at once when
/// they leave.
@fragment
fn bloomSeed(in: FullscreenVarying) -> @location(0) vec4f {
  let light = halve(in.uv);
  let dull = light / max(0.5 * luminance(light) * frame.exposure, 1.0);
  let inside = 0.5 - abs(in.uv - 0.5);
  return vec4f(mix(dull, light, smoothstep(0.0, 0.05, min(inside.x, inside.y))), 1.0);
}

fn halve(uv: vec2f) -> vec3f {
  let texel = 1.0 / vec2f(textureDimensions(bloomSource));
  var sum = textureSampleLevel(bloomSource, linearClamp, uv, 0.0).rgb * 4.0;
  for (var i = 0; i < 4; i++) {
    let o = vec2f(select(-1.0, 1.0, (i & 1) == 1), select(-1.0, 1.0, (i & 2) == 2));
    sum += textureSampleLevel(bloomSource, linearClamp, uv + o * texel, 0.0).rgb;
  }
  return min(sum / 8.0, vec3f(400.0));
}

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
    0.842479062253094, 0.0423282422610123, 0.0423756549057051,
    0.0784335999999992, 0.878468636469772, 0.0784336,
    0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  let outset = mat3x3f(
    1.19687900512017, -0.0528968517574562, -0.0529716355144438,
    -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
    -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  var x = inset * max(color, vec3f(1e-6));
  x = clamp((log2(x) + 12.47393) / 16.5, vec3f(0.0), vec3f(1.0));
  let x2 = x * x;
  let x4 = x2 * x2;
  x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
  // A touch of contrast and saturation over the neutral base look.
  x = pow(max(x, vec3f(0.0)), vec3f(1.12 + 0.4 * frame.night));
  x = mix(vec3f(luminance(x)), x, 1.28);
  return outset * x;
}

/// In the dark, eyes lose colour and see blue best. What is bright enough keeps its own, like lamps.
fn nightVision(color: vec3f) -> vec3f {
  let rods = dot(color, vec3f(0.08, 0.5, 0.42));
  let warmth = color.r / max(rods, 1e-5);
  // Neither does moonlight give as much blue as glowing plankton. The change is gradual, for red so faint
  // jumps with every lamp that leaves the view.
  let blue = color.b - 4.0 * color.r;
  let share = 0.7 * frame.night * falloff(0.2, 2.0, luminance(color)) * falloff(1.05, 2.8, warmth) * falloff(0.02, 0.3, blue);
  return mix(color, rods * vec3f(0.64, 0.92, 1.45), share);
}

/// The image on the screen of what the camera sees.
fn develop(color: vec3f, uv: vec2f) -> vec3f {
  let vignette = 1.0 - 0.22 * dot(uv - 0.5, uv - 0.5) * 2.0;
  return agx(nightVision(color * frame.exposure * exposureScale * vignette));
}

@fragment
fn present(in: FullscreenVarying) -> @location(0) vec4f {
  let texel = 1.0 / vec2f(textureDimensions(scene));
  let centre = textureSampleLevel(scene, linearClamp, in.uv, 0.0).rgb;
  var around = vec3f(0.0);
  for (var i = 0; i < 4; i++) {
    let o = array(vec2f(1.0, 0.0), vec2f(-1.0, 0.0), vec2f(0.0, 1.0), vec2f(0.0, -1.0))[i];
    around += compress(textureSampleLevel(scene, linearClamp, in.uv + o * texel, 0.0).rgb) * 0.25;
  }
  let soft = compress(centre);
  // Points of light in the dark must not get a black rim.
  let least = 0.8 * frame.night * soft;
  var color = expand(clamp(soft + (soft - around) * 0.35, least, vec3f(0.995)));
  color += 0.05 * textureSampleLevel(bloom, linearClamp, in.uv, 0.0).rgb;
  if (phenomena.rain + phenomena.hail > 0.0) {
    let drops = downpour(viewRay(in.uv));
    color = color * (1.0 - drops.a) + drops.rgb;
  }
  color = develop(color, in.uv);
  let grain = dither(in.position.xy, frame.index) - 0.5;
  color = clamp(color + grain / 255.0, vec3f(0.0), vec3f(1.0));
  return vec4f(color, 1.0);
}
