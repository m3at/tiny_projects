// Blurs the six faces around the camera into `panoramaMap`, which holds radiance times exposure, as nights would be
// lost in half floats without.

var faces: texture_2d_array<f32>;
var panoramaOut: texture_storage_2d_array<rgba16float, write>;
var panoramaBefore: texture_2d_array<f32>;

// Faces are drawn in turn, so each has the exposure of its own image.
var<uniform> faceExposures: array<vec4f, 6>;

const FACE_SIZE = 64.0;

/// The faces look towards +x, -x, +y, -y, +z, -z, as in renderer.ts.
fn faceSample(d: vec3f, lod: f32) -> vec3f {
  let a = abs(d);
  var layer = 0;
  var uv = vec2f(0.0);
  if (a.y >= a.x && a.y >= a.z) {
    layer = select(3, 2, d.y > 0.0);
    uv = vec2f(d.x, d.z * sign(d.y)) / a.y;
  } else if (a.x >= a.z) {
    layer = select(1, 0, d.x > 0.0);
    uv = vec2f(d.z * sign(d.x), -d.y) / a.x;
  } else {
    layer = select(5, 4, d.z > 0.0);
    uv = vec2f(-d.x * sign(d.z), -d.y) / a.z;
  }
  let s = textureLoad(faces, vec2i(clamp((uv * 0.5 + 0.5) * FACE_SIZE, vec2f(0.0), vec2f(FACE_SIZE - 1.0))), layer, 0).rgb;
  // The limit keeps glitter from speckling whatever is rough.
  return min(s * (frame.exposure / faceExposures[layer].x), vec3f(2000.0));
}

@compute @workgroup_size(8, 8)
fn blurPanorama(@builtin(global_invocation_id) id: vec3u) {
  let n = fromOctahedral((vec2f(id.xy) - 0.5) / (48.0 - 2.0));
  let layer = i32(id.z);
  let helper = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.9);
  let t = normalize(cross(helper, n));
  let b = cross(n, t);
  var sum = vec3f(0.0);
  var weights = 0.0;
  let diffuse = layer == 6;
  let roughness = sq(f32(layer) / 5.0);
  let a2 = sq(sq(max(roughness, 0.02)));
  let count = select(select(48, 6, layer == 0), 160, diffuse);
  for (var i = 0; i < count; i++) {
    let u = (f32(i) + 0.5) / f32(count);
    let phi = f32(i) * 2.39996323 + hash21(vec2f(id.xy)) * 6.28;
    var direction = n;
    var w = 1.0;
    if (diffuse) {
      let s = sqrt(u);
      direction = t * s * cos(phi) + b * s * sin(phi) + n * sqrt(1.0 - u);
    } else {
      let c = sqrt((1.0 - u) / (1.0 + (a2 - 1.0) * u));
      let s = sqrt(max(1.0 - c * c, 0.0));
      let h = t * s * cos(phi) + b * s * sin(phi) + n * c;
      direction = 2.0 * dot(n, h) * h - n;
      w = max(dot(direction, n), 0.0);
    }
    if (w <= 0.0) { continue; }
    sum += faceSample(direction, 0.0) * w;
    weights += w;
  }
  var light = sum / max(weights, 1e-6);
  if (diffuse) { light *= PI; }
  let before = textureLoad(panoramaBefore, id.xy, layer, 0).rgb * (frame.exposure / frame.prevExposure);
  textureStore(panoramaOut, id.xy, layer, vec4f(mix(before, light, max(0.12, frame.reset)), 1.0));
}
