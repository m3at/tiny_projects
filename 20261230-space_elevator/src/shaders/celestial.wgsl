// What is beyond the air: the moon and the Milky Way (milky_way.wgsl). Stars are points of their own (stars.wgsl).

fn toEquatorial(dir: vec3f) -> vec3f {
  // The celestial pole is north, -z.
  return vec3f(dot(dir, frame.vernal), dot(dir, frame.quarter), -dir.z);
}

var milkyWayMap: texture_2d<f32>;

fn milkyWay(dir: vec3f) -> vec3f {
  let e = toEquatorial(dir);
  return textureSampleLevel(milkyWayMap, linearClamp, octahedral(e), 0.0).rgb * 1e-6 * frame.sunlight;
}

/// The moon, lit by the sun, with its seas and the brightest craters.
fn moonDisc(dir: vec3f) -> vec4f {
  let d = dir - frame.moon * dot(dir, frame.moon);
  let along = dot(dir, frame.moon);
  let r = frame.moonRadius;
  if (along < 0.0 || dot(d, d) > sq(r * 1.02)) { return vec4f(0.0); }
  let axis = normalize(vec3f(0.05, 0.0, -1.0));
  let east = normalize(cross(frame.moon, axis));
  let north = cross(east, frame.moon);
  let q = vec2f(dot(d, east), dot(d, north)) / r;
  let depth = sqrt(max(1.0 - dot(q, q), 0.0));
  let n = east * q.x + north * q.y - frame.moon * depth;
  let own = vec3f(q, depth);
  var albedo = 0.12 + 0.07 * (starFbm(own * 6.0 + 4.0, 4) - 0.5);
  // Seas, as discs with ragged edges: centre and radius.
  let seas = array(
    vec3f(-0.32, 0.55, 0.36), vec3f(0.27, 0.45, 0.22), vec3f(0.48, 0.15, 0.24), vec3f(0.78, 0.28, 0.13),
    vec3f(0.72, -0.12, 0.2), vec3f(0.52, -0.25, 0.12), vec3f(-0.72, 0.25, 0.34), vec3f(-0.4, 0.05, 0.25),
    vec3f(-0.6, -0.38, 0.16), vec3f(-0.27, -0.33, 0.24), vec3f(0.05, 0.04, 0.12), vec3f(0.05, 0.82, 0.18));
  let ragged = 0.7 * (starFbm(own * 5.0, 4) - 0.5);
  var sea = 0.0;
  for (var i = 0; i < 12; i++) {
    let s = seas[i];
    sea = max(sea, falloff(0.8, 1.15, length(q - s.xy) / s.z + ragged * 2.0));
  }
  albedo *= 1.0 - 0.5 * sea;
  // Tycho, Copernicus, Kepler and their rays.
  let craters = array(vec3f(-0.14, -0.68, 0.05), vec3f(-0.33, 0.17, 0.035), vec3f(-0.61, 0.14, 0.025));
  for (var i = 0; i < 3; i++) {
    let o = q - craters[i].xy;
    let distance = length(o);
    let ray = pow(saturate(valueNoise(vec3f(atan2(o.y, o.x) * 4.0, f32(i) * 9.0, 0.0)) * 1.4 - 0.2), 2.0);
    albedo += 0.06 * falloff(0.2, 1.4, distance / (craters[i].z * mix(3.0, 14.0, ray)));
  }
  // Rough ground is almost as bright at its edge as in the middle.
  let lit = pow(saturate(dot(n, frame.sun) * 1.3), 0.6);
  let earthshine = 2e-5;
  let edge = falloff(1.0 - 1.2 * frame.pixelAngle / r, 1.0 + 0.4 * frame.pixelAngle / r, length(q));
  return vec4f(vec3f(1.04, 1.0, 0.94) * albedo * (lit + earthshine) * frame.sunlight / PI, edge);
}

/// Radiance from beyond the air, but for the disc of the sun (sun.wgsl).
fn celestial(dir: vec3f) -> vec3f {
  var light = milkyWay(dir);
  let moon = moonDisc(dir);
  light = mix(light, moon.rgb, moon.a);
  return light;
}
