// Light that the aircraft throws on its surroundings at night.

const HEAT = vec3f(1.0, 0.42, 0.14);
// Living light in the sea, from plankton that flashes where the water is stirred.
const PLANKTON = vec3f(0.015, 0.48, 1.0);

/// Irregular shimmer of the flame around 1.
fn flicker() -> f32 { return 1.0 + 0.05 * sin(frame.time * 71.0) + 0.05 * sin(frame.time * 113.0) + 0.04 * sin(frame.time * 191.0); }

/// Two short flashes in quick succession, up to 1.
fn strobe() -> f32 {
  let t = 1.4 * fract(frame.time / 1.4);
  return exp(-sq((t - 0.06) / 0.022)) + exp(-sq((t - 0.24) / 0.022));
}

/// Along the path, or along the nose of an aircraft that is slow enough to turn on the spot.
fn aircraftForward() -> vec3f {
  let right = trail[0].right;
  let path = trail[0].position - trail[1].position + vec3f(0.0, 0.0, 1e-4);
  return normalize(select(path, vec3f(right.z, 0.0, -right.x), trail[0].speed < 10.0));
}

/// Radiant intensity of the flames and of strobes that flash with a strength of `flashing`, in all directions.
fn aircraftGlow(flashing: f32) -> vec3f {
  return frame.night * (HEAT * 260.0 * trail[0].afterburner * flicker() + vec3f(0.85, 0.93, 1.0) * 120.0 * flashing);
}

/// Illuminance from lightning at a point, on a surface that faces it.
fn flashLight(p: vec3f) -> vec3f {
  let away = frame.flash.xyz - p;
  // In the great storm it reaches much further.
  let reach = mix(1e6, 3e7, tempestPresence());
  return frame.night * frame.flash.w * LIGHTNING_COLOR * 0.9 * reach / (dot(away, away) + reach);
}

/// Illuminance on level ground at `p`: from lightning, flames, strobes, and a landing light that comes
/// on low above the ground.
fn lampLight(p: vec3f) -> vec3f {
  if (frame.night <= 0.0) { return vec3f(0.0); }
  let craft = trail[0].position;
  let away = p - craft;
  let range = dot(away, away);
  let flash = flashLight(p) * normalize(frame.flash.xyz - p).y;
  if (range > 640000.0) { return flash; }
  let ahead = aircraftForward();
  let behind = away + ahead * 9.0;
  let square = dot(behind, behind) + 20.0;
  // At full strength the strobes would make the whole sea pulse in low flight.
  var light = flash + aircraftGlow(0.25 * strobe()) * max(-behind.y, 0.0) / (square * sqrt(square));
  let low = falloff(90.0, 220.0, -away.y);
  if (low > 0.0) {
    let aim = normalize(ahead - vec3f(0.0, 0.12, 0.0));
    let distance = sqrt(range);
    let off = length(away / distance - aim);
    let beam = exp(-sq(off / 0.09)) + 0.25 * exp(-sq(off / 0.22));
    light += frame.night * low * vec3f(1.0, 0.86, 0.62) * 6000.0 * beam * sqrt(saturate(-away.y / distance)) / (range + 400.0);
  }
  return light;
}
