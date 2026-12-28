// Everything behind the clouds: sky, sun, cirrus, islands and ocean. Outputs radiance and distance.

@group(0) @binding(41) var<storage, read> ambient: Ambient;
@group(0) @binding(51) var approach: texture_2d_array<f32>;
@group(0) @binding(46) var<storage, read> cloudCover: array<f32>;

struct SurfaceOutput {
  // Radiance, and the opacity of high clouds in it that may also hide the cumulus.
  @location(0) color: vec4f,
  @location(1) distance: vec4f,
}

const SKY = 1e7;

/// Radiance of the land, or else of the sea, at a distance, or of the open sky.
fn background(in: SurfaceVarying, uv: vec2f, dir: vec3f, distance: f32, land: bool, noise: f32) -> vec3f {
  if (distance < SKY) {
    let haze = aerialPerspective(uv, distance);
    if (land) { return shadeTerrain(dir, distance, noise) * haze.a + haze.rgb; }
    return shadeOcean(dir, distance, in.wake, noise) * haze.a + haze.rgb;
  }

  var color = skyRadiance(dir) + nightSky(dir, viewRay(in.uv)) + rareSky(dir, noise);
  let mu = dot(dir, frame.sun);
  let edge = acos(clamp(mu, -1.0, 1.0)) / SUN_ANGULAR_RADIUS;
  if (edge < 1.3) {
    let limb = sqrt(max(1.0 - edge * edge, 0.0));
    let r = ATMO_BOTTOM + frame.altitude * 1e-3;
    // Well below the physical radiance, which would only drown the bloom.
    color += frame.sunlight * transmittanceTo(r, dir.y) * 60.0 * (0.3 + 0.7 * limb) * falloff(0.9, 1.1, edge);
  }
  return color;
}

@fragment
fn drawSurface(in: SurfaceVarying) -> SurfaceOutput {
  let uv = in.uv + frame.jitter / frame.size;
  let dir = viewRay(uv);
  let noise = dither(floor(in.position.xy), frame.index);
  let block = vec2u(in.position.xy) / COVER_BLOCK;
  let covered = cloudCover[block.y * coverBlocks().x + block.x];
  // Opaque clouds hide what is beyond, so land is not looked for there.
  let cover = select(1e9, covered, covered > 0.0);
  let ahead = textureLoad(approach, vec2u(in.position.xy / APPROACH_TILE), 0, 0).rg;
  let sea = intersectShell(dir, 0.0).x;
  // The ray meets no land before `ahead.r`.
  let shore = castTerrain(dir, ahead.r, min(select(TERRAIN_RANGE, min(sea, TERRAIN_RANGE), sea > 0.0), cover));
  let end = select(select(SKY, sea, sea > 0.0), shore, shore > 0.0);

  // The high clouds are in front of the plumes from above, and behind them from below.
  let above = frame.altitude > CLOUD_CEILING;
  if (!above && end > cover) { return SurfaceOutput(vec4f(0.0), vec4f(end)); }
  var high = HighClouds(vec4f(0.0), end);
  if (above || end == SKY) { high = highClouds(uv, dir, end, noise); }
  var plume = vec4f(0.0, 0.0, 0.0, 1.0);
  if (EVERYTHING && ahead.g > 0.0) { plume = plumes(dir, end, noise); }
  var color = vec3f(0.0);
  if (high.color.a < 0.98 && end <= cover) { color = background(in, uv, dir, end, shore > 0.0, noise); }
  if (above) { color = color * plume.a + plume.rgb; }
  color = color * (1.0 - high.color.a) + high.color.rgb;
  if (!above) { color = color * plume.a + plume.rgb; }
  return SurfaceOutput(vec4f(color, select(0.0, high.color.a, above)), vec4f(high.distance));
}
