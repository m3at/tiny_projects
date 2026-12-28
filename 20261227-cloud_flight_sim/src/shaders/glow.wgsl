// Lamps at night: the lights themselves, their pools on the ground, their reflections in the water and
// the beams of lighthouses. All of these add light to the finished scene. Puffs of spray are drawn the same way,
// but hide what is behind them. The kinds are generated
// from world.ts.

var<storage, read> glows: array<Glow>;

struct Glow {
  // Relative to the camera but for y, which is above the ground or the sea.
  position: vec3f,
  radius: f32,
  // Radiance of the lamp.
  color: vec3f,
  grounded: f32,
  // Of a beam.
  axis: vec3f,
  kind: f32,
}

struct GlowVarying {
  @builtin(position) position: vec4f,
  @location(0) world: vec3f,
  @location(1) corner: vec2f,
  @location(2) @interpolate(flat) lamp: vec3f,
  @location(3) @interpolate(flat) color: vec3f,
  @location(4) @interpolate(flat) axis: vec3f,
  @location(5) @interpolate(flat) kind: u32,
  @location(6) @interpolate(flat) radius: f32,
  // How far a beam gets before it meets land.
  @location(7) @interpolate(flat) reach: f32,
}

const BEAM_LENGTH = 7000.0;
// Tangent of a beam's half width.
const BEAM_SPREAD = 0.016;
// What stray light around the beam adds to that.
const BEAM_HALO = 3.5;

/// Half width of a beam at a distance from its lamp, but no less than can be drawn.
fn beamWidth(radius: f32, along: f32, range: f32) -> f32 {
  return max(radius + BEAM_SPREAD * along, 0.7 * frame.pixelAngle * range);
}

/// How far the light of a beam reaches, and the sine of the angle that it fans out to on either side.
const CAST_REACH = 9000.0;
const CAST_FAN = 0.2;

/// Directions around the part of the screen where a beam can light up clouds: from the zenith to the nadir
/// between the outlines of its fan, or on both sides of the view from within the fan. Clouds are never
/// below the horizon of who flies low.
fn castCorner(i: u32, lamp: vec2f, axis: vec2f) -> vec3f {
  let far = CAST_REACH * CAST_FAN * turned(axis);
  let corners = array(lamp - 30.0 * axis, lamp + CAST_REACH * axis + far, lamp + CAST_REACH * axis - far);
  var outline = array(vec2f(0.0), vec2f(0.0));
  for (var k = 0; k < 3; k++) {
    let a = corners[k];
    let b = corners[(k + 1) % 3];
    let c = corners[(k + 2) % 3];
    let sides = vec2f(a.x * b.y - a.y * b.x, a.x * c.y - a.y * c.x);
    if (all(sides >= vec2f(0.0))) { outline[0] = a; }
    if (all(sides <= vec2f(0.0))) { outline[1] = a; }
  }
  if (all(outline[0] == vec2f(0.0)) || all(outline[1] == vec2f(0.0))) {
    if (abs(frame.forward.y) > 0.6) {
      let corner = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
      return frame.forward + corner.x * frame.right + corner.y * frame.up;
    }
    let ahead = frame.forward.xz;
    let aside = turned(ahead);
    outline = array(0.2 * ahead - aside, 0.2 * ahead + aside);
  }
  if (i == 0u) { return vec3f(0.0, 1.0, 0.0); }
  if (i == 3u && frame.altitude > 400.0) { return vec3f(0.0, -1.0, 0.0); }
  let edge = normalize(outline[min(i, 2u) - 1u]);
  return vec3f(edge.x, 0.0, edge.y);
}

@vertex
fn glowVertex(@builtin(vertex_index) i: u32, @builtin(instance_index) index: u32) -> GlowVarying {
  let glow = glows[index];
  let kind = u32(glow.kind);
  let corner = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
  var lamp = glow.position;
  var ground = 0.0;
  if (glow.grounded > 0.0) { ground = max(landHeight(lamp), 0.0); }
  lamp.y += ground - altitudeAt(vec3f(lamp.x, 0.0, lamp.z));
  let range = length(lamp);
  if (kind == CAST) {
    let ray = castCorner(i, lamp.xz, glow.axis.xz);
    // Behind everything that has been drawn.
    let clip = project(ray);
    return GlowVarying(vec4f(clip.xy, 1e-7 * clip.w, clip.w), ray, corner, lamp, glow.color, glow.axis, kind, glow.radius, 0.0);
  }
  let toCamera = -lamp / range;
  var p = lamp;
  var color = glow.color;
  var reach = 40.0;
  if (kind == PUFF) {
    let right = normalize(cross(vec3f(0.0, 1.0, 0.0), toCamera));
    p += (corner.x * right + corner.y * cross(toCamera, right)) * glow.radius;
  } else if (kind == SPRITE) {
    // What is smaller than a pixel spreads its light over one.
    let size = max(glow.radius, 0.9 * frame.pixelAngle * range);
    let right = normalize(cross(vec3f(0.0, 1.0, 0.0), toCamera));
    p += (corner.x * right + corner.y * cross(toCamera, right)) * size * 1.6 + toCamera * 0.5;
    color *= sq(glow.radius / size);
  } else if (kind == POOL) {
    let reach = 14.0;
    p += vec3f(corner.x, 0.0, corner.y) * reach;
    p.y += max(landHeight(p), 0.0) - altitudeAt(p);
  } else if (kind == STREAK) {
    // Covers the water whose facets need no more than a slope of 0.35 to mirror the lamp, as far as they
    // are bright enough to see.
    let height = altitudeAt(lamp);
    let steep = frame.altitude / range;
    let strength = sqrt(PI * luminance(color)) * glow.radius;
    let away = min(0.92 * length(lamp.xz), 40.0 * strength * (1.0 + 0.15 / max(steep, 0.03)));
    let along = mix(min(height / (steep + 0.75), away), away, 0.5 + 0.5 * corner.y);
    let heading = normalize(toCamera.xz);
    let level = lamp.xz + heading * along
      + turned(heading) * corner.x * (0.5 + 0.35 * (height + steep * along));
    p = vec3f(level.x, 0.0, level.y);
    p.y = -altitudeAt(p);
  } else {
    for (var k = 0; k < 64 && reach < BEAM_LENGTH; k++) {
      let ahead = lamp + glow.axis * reach;
      if (landHeight(ahead) > altitudeAt(ahead)) { break; }
      reach *= 1.085;
    }
    let along = BEAM_LENGTH * (0.5 + 0.5 * corner.y);
    let side = normalize(cross(glow.axis, lamp + glow.axis * along) + 1e-5);
    p += glow.axis * along;
    p += side * corner.x * beamWidth(glow.radius, along, length(p)) * BEAM_HALO;
  }
  return GlowVarying(project(p), p, corner, lamp, color, glow.axis, kind, glow.radius, reach);
}

/// Brightness across a beam, `x` half widths from its middle.
fn beamProfile(x: f32) -> f32 { return (exp(-1.5 * x * x) + 0.12 * exp(-1.3 * x)) * falloff(0.6 * BEAM_HALO, BEAM_HALO, x); }

/// The lens of a lighthouse spreads its beams upwards, where they sweep over the clouds.
fn castOnClouds(in: GlowVarying, dir: vec3f, uv: vec2f) -> vec3f {
  let texel = texelAt(uv);
  let clear = textureLoad(resolvedClouds, texel, 0).a;
  if (clear > 0.98) { discard; }
  let range = textureLoad(resolvedDistance, texel, 0).r;
  let away = dir * range - in.lamp;
  let level = max(length(away.xz), 1.0);
  let aside = (away.x * in.axis.z - away.z * in.axis.x) / level;
  if (abs(aside) > CAST_FAN || dot(away, in.axis) < 0.0) { discard; }
  let fan = exp(-sq(aside / 0.09) - 3.0 * max(away.y, 0.0) / level);
  let light = in.color * PI * sq(in.radius) / dot(away, away);
  return 110.0 * light * fan * (1.0 - clear) * aerialPerspective(uv, range).a * falloff(0.7 * CAST_REACH, CAST_REACH, length(away));
}

@fragment
fn glowFragment(in: GlowVarying) -> @location(0) vec4f {
  var range = length(in.world);
  let dir = in.world / range;
  let uv = screenUv(in.world);
  if (in.kind == CAST) { return vec4f(castOnClouds(in, dir, uv), 0.0); }
  let ground = groundBehind(uv);
  var light = vec3f(0.0);
  var seen = 1.0;
  // From radiance to the illuminance at a metre.
  let intensity = in.color * PI * sq(in.radius);
  if (in.kind == PUFF) {
    let billow = detailAt((in.world - in.lamp) / 6.0 + in.radius * 0.2, 0.0);
    let cover = in.color.r * smoothstep(0.1, 0.9, 1.0 - length(in.corner) + 0.7 * (billow.r - 0.5))
      * smoothstep(0.0, 0.8, ground - range);
    let texel = texelAt(uv);
    let air = aerialPerspective(uv, range);
    let scattered = 0.75 * (directLight(altitudeAt(in.world)) * cloudShadow(in.world) * (0.15 + 0.6 * henyeyGreenstein(dot(dir, frame.light), 0.5)) + skyOver(in.world));
    return vec4f(scattered * air.a + air.rgb, 1.0) * cover * textureLoad(resolvedClouds, texel, 0).a;
  }
  if (in.kind == SPRITE) {
    light = in.color * exp(-3.0 * dot(in.corner, in.corner)) * falloff(0.5, 1.0, length(in.corner));
    seen = smoothstep(-1.0, 1.0, ground * 1.001 - range);
  } else if (in.kind == POOL) {
    let away = in.lamp - in.world;
    let d2 = dot(away, away);
    light = 0.3 / PI * intensity * max(away.y, 0.0) / (d2 * sqrt(d2)) * falloff(0.3, 1.0, length(in.corner));
    seen = liesOn(ground, range);
  } else if (in.kind == STREAK) {
    // Most of it is on land, or behind something, and what follows takes time.
    let shallow = landHeight(in.world);
    seen = liesOn(ground, range) * falloff(-0.6, 0.2, shallow);
    if (seen == 0.0) { discard; }
    let away = in.lamp - in.world;
    let toLamp = normalize(away);
    let slant = max(-dir.y - range / EARTH_RADIUS, 0.0);
    let footprint = range * frame.pixelAngle;
    let heading = normalize(dir.xz);
    let across = turned(heading) * footprint;
    let along = heading * footprint / max(slant, 0.02);
    let wave = sampleWaves(in.world.xz, across, along);
    // The bays are calmer than the sea.
    let variance = 0.3 * vec2f(unresolvedVariance(length(along)), unresolvedVariance(footprint)) + 1.5e-3;
    light = 2.0 * intensity / dot(away, away) * glitter(-dir, toLamp, 0.6 * wave.slope, heading, variance, slant);
    light *= falloff(0.7, 1.0, abs(in.corner.x)) * falloff(0.6, 1.0, in.corner.y);
  } else {
    // Where the line of sight passes closest to the axis of the beam.
    let mu = dot(dir, in.axis);
    let across = max(1.0 - mu * mu, 1e-4);
    let along = (mu * dot(dir, in.lamp) - dot(in.axis, in.lamp)) / across;
    range = dot(dir, in.lamp + in.axis * along);
    if (along < 0.0 || range < 0.0) { discard; }
    let width = in.radius + BEAM_SPREAD * along;
    let drawn = beamWidth(in.radius, along, range);
    let x = length(dir * range - in.lamp - in.axis * along) / drawn;
    // Light that the haze scatters out of the beam on the way through it.
    let path = 2.0 * width / max(sqrt(across), 0.03);
    let haze = 1.0e-4 * exp(-altitudeAt(dir * range) / 1200.0);
    light = intensity / sq(width) * (width / drawn) * haze * path * mix(henyeyGreenstein(mu, 0.6), 0.08, 0.3)
      * beamProfile(x) * exp(-along / 2500.0) * smoothstep(0.0, 6.0, along) * falloff(0.1, 1.0, along / BEAM_LENGTH)
      * step(along, in.reach);
    seen = smoothstep(-0.05, 0.05, ground / range - 1.0);
    // It ends on a hillside that faces it, which it lights up.
    let hit = dir * min(ground, 2e4) - in.lamp;
    let far = dot(hit, in.axis);
    if (far > 0.0 && landHeight(hit + in.lamp) > 1.0) {
      let spot = in.radius + BEAM_SPREAD * far;
      light = light * seen + 0.08 * intensity / sq(spot) * beamProfile(length(hit - in.axis * far) / spot)
        * exp(-far / 2500.0) * falloff(-0.5, 0.8, in.corner.y) * falloff(1.1, 1.3, far / in.reach)
        * smoothstep(0.0, 1.0, (landHeight(hit + in.lamp + in.axis * 6.0) - landHeight(hit + in.lamp - in.axis * 6.0)) / 12.0);
      seen = 1.0;
    }
  }
  seen *= cloudsBefore(uv, range).a;
  return vec4f(light * seen * aerialPerspective(uv, range).a, 0.0);
}
