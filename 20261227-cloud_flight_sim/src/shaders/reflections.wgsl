// A small panorama of the world for the aircraft's glossy skin to mirror: sky, clouds and sea, without the
// sun itself. Rows lie closer together near the horizon, where most of the detail is.

@group(0) @binding(41) var<storage, read> ambient: Ambient;
@group(0) @binding(73) var reflectionsOut: texture_storage_2d<rgba16float, write>;

const PANORAMA = vec2f(192.0, 64.0);

/// The sky, as far as the great storm does not hide it.
fn openSky(dir: vec3f) -> vec3f {
  let gloom = tempestGloom(vec3f(0.0));
  let radius = length(frame.tempest.xy);
  let within = saturate(4.0 * gloom) * smoothstep(5500.0, 6800.0, radius) * falloff(22000.0, 26000.0, radius);
  let grey = luminance(ambient.sky / belowTempest(gloom));
  return mix(skyRadiance(dir), 0.5 * grey * belowTempest(1.0), max(within, tempestAbove(vec3f(0.0), dir)));
}

/// Light from the open sky, or from the sea below the horizon.
fn beyond(dir: vec3f) -> vec3f {
  if (dir.y > 0.0) { return openSky(dir); }
  let steep = -dir.y;
  let facing = schlick(steep);
  let h = normalize(frame.light - dir);
  let glitter = exp(-(1.0 / sq(h.y) - 1.0) / 0.03) / (0.12 * PI * max(steep, 0.12));
  let sea = ambient.ground + openSky(vec3f(dir.x, max(steep, 0.02), dir.z)) * (0.02 + 0.5 * facing)
    + directLight(0.0) * 0.03 * glitter * step(0.0, frame.light.y);
  return mix(openSky(normalize(vec3f(dir.x, 0.01, dir.z))), sea, exp(-frame.altitude / (30000.0 * steep + 1.0)));
}

/// Renders a few rows each frame, or all of them after a cut.
@compute @workgroup_size(8, 8)
fn reflectionsMain(@builtin(global_invocation_id) id: vec3u) {
  let row = id.y + select(frame.index % 8u * 8u, 0u, frame.reset == 1.0);
  let uv = (vec2f(f32(id.x), f32(row)) + 0.5) / PANORAMA;
  let s = 1.0 - 2.0 * uv.y;
  let up = s * abs(s);
  let turn = 2.0 * PI * uv.x;
  let dir = vec3f(vec3f(sin(turn), 0.0, -cos(turn)) * sqrt(1.0 - up * up) + vec3f(0.0, up, 0.0));

  let sun = directLight(1500.0) * (0.16 + 0.35 * henyeyGreenstein(dot(dir, frame.light), 0.7));
  var light = vec3f(0.0);
  var through = 1.0;
  var t = 60.0;
  for (var i = 0; i < 20 && through > 0.05; i++) {
    let p = dir * t;
    let stride = 0.3 * t;
    let c = toCloudSpace(p);
    // Voxels as wide as the strides, or the edges of clouds would come out torn.
    let level = max(clipLevel(p, 0.0), u32(clamp(log2(stride / VOXEL), 0.0, f32(CLIP_LEVELS - 1u))));
    let opacity = 1.0 - exp(-meanDensity(c, level) * EXTINCTION * stride * 0.5);
    if (opacity > 0.0) {
      let shade = shadowing(sampleLight(c, level).r);
      light += through * opacity * (sun * shade + mix(ambient.ground, ambient.sky, 0.3 + 0.6 * saturate(c.y / 2500.0)));
      through *= 1.0 - opacity;
    }
    t += stride;
  }
  textureStore(reflectionsOut, vec2u(id.x, row), vec4f(light + through * beyond(dir), 1.0));
}
