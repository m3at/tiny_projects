// Waterspouts below the great storm: a rope of cloud in closed form, from the spray at its foot to the
// base of the storm.

struct Spout {
  // Foot at sea level, xz relative to the camera, and how far the top is from being above it.
  foot: vec2f,
  lean: vec2f,
  height: f32,
  // Of the rope where it is narrowest.
  radius: f32,
  strength: f32,
  phase: f32,
}

/// Middle of the rope, xz relative to the foot, at a share `s` of its height.
fn ropeAt(spout: Spout, s: f32) -> vec2f {
  let sway = vec2f(sin(5.1 * s + spout.phase - 0.5 * frame.time), cos(3.7 * s + 2.0 * spout.phase - 0.38 * frame.time))
    + 0.35 * vec2f(sin(13.0 * s - 1.1 * frame.time), cos(11.0 * s - 0.9 * frame.time + spout.phase));
  return spout.lean * s * s + sway * spout.radius * 2.6 * sin(PI * saturate(s));
}

/// Lays the waterspouts into `layers`, in front of the rain there.
fn waterspouts(layers: Layers, uv: vec2f, dir: vec3f, surface: f32, clouds: f32, noise: f32) -> Layers {
  var out = layers;
  let across = max(length(dir.xz), 0.05);
  let toRight = vec3f(-dir.z, 0.0, dir.x) / across;
  for (var i = 0u; i < phenomena.spoutCount; i++) {
    let spout = phenomena.spouts[i];
    let bound = length(spout.lean) + 16.0 * spout.radius;
    if (dot(spout.foot, dir.xz) < -bound * across || abs(dot(spout.foot, toRight.xz)) > bound) { continue; }

    // Where the ray comes closest to the rope, which is nearly upright.
    var t = max(dot(spout.foot, dir.xz) / sq(across), 0.0);
    var s = 0.0;
    for (var j = 0; j < 4; j++) {
      s = altitudeAt(dir * t) / spout.height;
      t = max(dot(spout.foot + ropeAt(spout, clamp(s, 0.0, 1.1)), dir.xz) / sq(across), 0.0);
    }
    let p = dir * t;
    let height = altitudeAt(p);
    s = height / spout.height;
    if (s > 1.1 || t <= 0.0) { continue; }
    let offset = p.xz - spout.foot - ropeAt(spout, clamp(s, 0.0, 1.1));
    let miss = dot(offset, toRight.xz);
    let turn = spout.phase + 2.2 * frame.time;

    // The rope: a hollow wall of cloud, twisted into strands and torn at its edges, which opens out into the base.
    let radius = spout.radius * (0.75 + 0.45 * s + 8.0 * sq(sq(s)));
    let x = miss / radius;
    let twist = asin(clamp(x, -1.0, 1.0)) / (2.0 * PI);
    let rise = height / 1100.0 - 0.09 * frame.time;
    let strands = textureSampleLevel(shapeTile, linearRepeat, vec3f(twist - 0.12 * turn, rise * 0.35 + 1.6 * twist, spout.phase), 0.0);
    let torn = textureSampleLevel(detailTile, linearRepeat, vec3f(twist * 1.5 - 0.2 * turn, rise * 2.0 + 2.0 * twist, spout.phase), 0.0);
    let q = x / (0.45 + 0.75 * strands.r + 0.8 * (torn.r - 0.38));
    let wall = sqrt(max(1.0 - q * q, 0.0)) - 0.8 * sqrt(max(0.62 - q * q, 0.0));
    var tau = 3.2 * wall * (0.25 + 1.3 * strands.g + 0.7 * torn.g) * smoothstep(0.0, 0.05, s) * falloff(0.75, 1.05, s) * falloff(0.75, 1.0, abs(q));
    if (height < 0.0 || t > surface) { tau = 0.0; }

    // Spray whirls up around the foot.
    let reach = spout.radius * 5.0;
    var spray = 0.0;
    let half = sqrt(max(sq(reach) - sq(miss), 0.0)) / across;
    let start = max(t - half, 0.0);
    let stride = (min(t + half, surface) - start) / 6.0;
    if (half > 0.0 && stride > 0.0 && height < 2.0 * reach) {
      for (var j = 0; j < 6; j++) {
        let v = dir * (start + (f32(j) + mix(0.3, 0.7, noise)) * stride);
        let level = altitudeAt(v);
        let around = v.xz - spout.foot;
        let r = length(around) / reach;
        let spiral = atan2(around.y, around.x) + turn * 0.5 - 2.5 * r;
        let whirl = textureSampleLevel(detailTile, linearRepeat, vec3f(cos(spiral) * r, level / reach - 0.25 * frame.time, sin(spiral) * r) * 0.8, 0.0);
        // High and thin in the middle, low further out.
        let top = reach * (0.12 + 0.55 * exp(-6.0 * r * r)) * (0.3 + 1.6 * whirl.r);
        spray += 0.012 * stride * falloff(0.25, 1.0, r) * exp(-max(level, 0.0) / top) * smoothstep(0.25, 0.65, whirl.g);
      }
    }
    let opacity = spout.strength * (1.0 - exp(-tau - spray));
    if (opacity <= 0.002) { continue; }

    let round = clamp(x, -1.0, 1.0);
    let normal = toRight * round - vec3f(dir.x, 0.0, dir.z) / across * sqrt(1.0 - round * round);
    let lit = opticalDepthAt(p);
    let shadow = exp(-lit.w * textureSampleLevel(lightField, linearRepeat, lit.xyz, 0.0).r);
    let sun = directLight(height) * shadow * (0.1 + 0.2 * saturate(dot(normal, frame.light) + 0.3));
    let grey = mix(ambient.ground, ambient.sky, 0.4 + 0.3 * s) / belowTempest(tempestGloom(vec3f(0.0)));
    // Paler where it is lit from below the edge of the storm, dark where it nears the base.
    let around = luminance(grey * underTempest(tempestGloom(p))) * vec3f(0.77, 1.05, 0.96) * mix(1.9, 0.7, saturate(s * 1.3));
    // The light gets through where the wall is seen edge-on, and is lost in the middle.
    let relief = (0.5 + 0.8 * strands.r + 0.5 * (torn.b - 0.5)) * mix(0.75, 1.35, smoothstep(0.35, 0.9, abs(q)));
    let white = mix(relief, 1.6, spray / max(tau + spray, 1e-3));
    let haze = airTowards(uv, dir, t);
    let light = (sun + around * white + LIGHTNING_COLOR * stormGlow(p) * 0.7) * haze.a + haze.rgb;
    let layer = vec4f(light * opacity, 1.0 - opacity);
    if (t < clouds) {
      out.front = vec4f(layer.rgb + layer.a * out.front.rgb, layer.a * out.front.a);
    } else {
      out.behind = vec4f(layer.rgb + layer.a * out.behind.rgb, layer.a * out.behind.a);
    }
  }
  return out;
}
