// Ice clouds as they look from above the air: not the fibres that one sees from below, but single veils, so thin that
// the sea shows through, densest near the end where a storm fed them and frayed downwind; now and then the
// long streak of a jet; and bare sky between. Lengths in kilometres.

struct Veil {
  // The middle of its upwind edge, or of a streak.
  place: vec2f,
  // Where the wind blows to, anticlockwise from the east.
  turn: f32,
  // How far it drifts before nothing is left, and half its width. A streak reaches as far both ways.
  length: f32,
  width: f32,
  depth: f32,
  streak: bool,
}

/// Placed by hand, for the scenes that look down through them, and clear of the great atoll.
const VEILS = array(
  Veil(vec2f(160.0, 95.0), 0.45, 260.0, 52.0, 0.13, false), Veil(vec2f(300.0, 330.0), 0.7, 330.0, 75.0, 0.13, false),
  Veil(vec2f(130.0, 400.0), 0.25, 340.0, 4.5, 0.13, true), Veil(vec2f(-165.0, 200.0), 2.5, 240.0, 46.0, 0.12, false),
  Veil(vec2f(-90.0, 640.0), 0.4, 300.0, 70.0, 0.13, false), Veil(vec2f(-130.0, -190.0), 3.6, 280.0, 60.0, 0.13, false),
  Veil(vec2f(220.0, -170.0), 0.1, 320.0, 5.0, 0.13, true), Veil(vec2f(-520.0, -40.0), 2.9, 320.0, 80.0, 0.13, false));
const VEIL_COUNT = 8;

/// How far they take the place of the fibres of cirrus.wgsl. From far out, the maps of the weather have the ice.
fn veilShare() -> f32 {
  return smoothstep(14.0, 40.0, frame.altitude * 1e-3) * falloff(700.0, 1200.0, frame.altitude * 1e-3);
}

/// Optical depth of the ice above a place.
fn veilDepth(q: vec2f, footprint: f32) -> f32 {
  var veils = VEILS;
  var depth = 0.0;
  for (var i = 0; i < VEIL_COUNT; i++) {
    let v = veils[i];
    let o = q - v.place;
    if (dot(o, o) > sq(1.3 * v.length)) { continue; }
    // Downwind, and across, along an arc.
    let x = o.x * cos(v.turn) + o.y * sin(v.turn);
    let y = o.y * cos(v.turn) - o.x * sin(v.turn) + x * x / 900.0;
    if (v.streak) {
      depth = max(depth, v.depth * exp(-sq(y / v.width)) * smoothstep(1.0, 0.3, abs(x) / v.length));
      continue;
    }
    // Wider the further it has drifted, from a round front.
    let far = saturate(x / v.length);
    let width = v.width * (0.8 + 0.7 * far);
    if (far == 1.0 || x < 0.7 * y * y / width - 17.0 || abs(y) > 1.6 * width) { continue; }
    // The front is uneven, as the updraughts below come and go.
    let lobes = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q, 60.0) / 260.0, max(noiseLevel(260.0, footprint), 2.5)).g;
    let edge = smoothstep(0.0, 90.0, x - 0.7 * y * y / width + 60.0 * (lobes - 0.5));
    // Nearly smooth inside, and thinner all the way downwind, where some faint fibres fan out.
    let fan = textureSampleLevel(detailNoise, linearRepeat, vec3f(y / width * 0.9, 0.06 * far, v.turn), noiseLevel(1.1 * width, footprint)).b;
    let fibres = 1.0 + 0.7 * (fan - 0.5) * smoothstep(0.25, 0.8, far);
    depth = max(depth, v.depth * edge * sq(1.0 - far) * sq(max(1.0 - sq(y / (1.5 * width)), 0.0)) * fibres);
  }
  return depth;
}

/// Share of the sun that they let through to a place on the ground, far from where they seem to stand.
fn veilShade(q: vec2f, toSun: vec3f, footprint: f32) -> f32 {
  let share = veilShare();
  if (share == 0.0 || toSun.y < 0.05) { return 1.0; }
  return exp(-0.8 * share * veilDepth(q + toSun.xz / toSun.y * CIRRUS_KM, max(footprint, 1.0)));
}
