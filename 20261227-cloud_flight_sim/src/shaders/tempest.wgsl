// The great storm: a mothership of cloud around an eye, under an anvil far wider than itself. Baked
// once by tempest_bake.wgsl into volumes around its axis, by angle, radius and height, so that it can
// turn without being computed again. Horizontal positions are relative to its centre.
//   tempestField: r = signed distance to the smooth envelope (m), g = how dense the cloud is,
//                 b = billow amplitude (m), a = how laminar: 0 boils, 1 is drawn out into striations
//   tempestLight: optical depth r = to the sun, g = to the zenith, b = to the ground, a = towards open
//                 air at the same height, inwards near the eye; does not turn

@group(0) @binding(80) var tempestField: texture_3d<f32>;
@group(0) @binding(81) var tempestLight: texture_3d<f32>;

const TEMPEST_FIELD_SIZE = vec3f(384.0, 128.0, 64.0);
const TEMPEST_LIGHT_SIZE = vec3f(96.0, 64.0, 32.0);
// The volumes reach from here to the edge of the anvil, and up to the top.
const TEMPEST_INNER = 2500.0;
const TEMPEST_REACH = 78000.0;
const TEMPEST_TOP = 22000.0;
// Extinction of its core (1/m), thinner than that of a cumulus: ice and rain in place of droplets.
const TEMPEST_EXTINCTION = 0.085;

// Displacements in metres: striations, pouches below the anvil, billows of the second size and on.
const TEMPEST_RIBS = 1300.0;
const TEMPEST_POUCHES = 520.0;
const TEMPEST_LUMPS = 420.0;
const TEMPEST_DETAIL = 95.0;
const TEMPEST_FINE = 26.0;

/// Radii are spaced more closely near the eye.
fn tempestCoord(angle: f32, radius: f32, height: f32, size: vec3f) -> vec3f {
  let u = pow(clamp((radius - TEMPEST_INNER) / (TEMPEST_REACH - TEMPEST_INNER), 0.0, 1.0), 0.6);
  let across = clamp(vec2f(u, height / TEMPEST_TOP), 0.5 / size.yz, 1.0 - 0.5 / size.yz);
  return vec3f(angle / (2.0 * PI), across);
}

fn tempestRadius(u: f32) -> f32 {
  return TEMPEST_INNER + (TEMPEST_REACH - TEMPEST_INNER) * pow(u, 1.0 / 0.6);
}

/// Of a camera-relative point; y is the altitude.
fn toTempest(p: vec3f) -> vec3f {
  return vec3f(p.x - frame.tempest.x, altitudeAt(p), p.z - frame.tempest.y);
}

fn tempestDepths(v: vec3f) -> vec4f {
  return textureSampleLevel(tempestLight, linearRepeat,
    tempestCoord(atan2(v.z, v.x), length(v.xz), v.y, TEMPEST_LIGHT_SIZE), 0.0);
}
