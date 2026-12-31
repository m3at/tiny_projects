// The light that things receive from all around: a small panorama of the backdrop, blurred in steps.

const PANORAMA_SIZE = 48.0;
const BLURS = 6;

var panoramaMap: texture_2d_array<f32>;

fn panoramaAt(dir: vec3f, layer: i32) -> vec3f {
  let uv = (octahedral(dir) * (PANORAMA_SIZE - 2.0) + 1.0) / PANORAMA_SIZE;
  return textureSampleLevel(panoramaMap, linearClamp, uv, layer, 0.0).rgb / frame.exposure;
}

/// Radiance of the natural surroundings, seen through a lobe as wide as `roughness` makes it.
fn environment(dir: vec3f, roughness: f32) -> vec3f {
  let level = sqrt(saturate(roughness)) * f32(BLURS - 1);
  let i = min(i32(level), BLURS - 2);
  return mix(panoramaAt(dir, i), panoramaAt(dir, i + 1), level - f32(i));
}

/// Irradiance of the surroundings, without the disc of the sun.
fn irradiance(normal: vec3f) -> vec3f { return panoramaAt(normal, BLURS); }
