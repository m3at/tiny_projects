// Paints the Milky Way once, over the whole sky in equatorial coordinates, on an unfolded octahedron.

var milkyWayOut: texture_storage_2d<rgba16float, write>;
var<uniform> bakeFrom: vec4u;

/// A disc seen from inside, with its bulge, star clouds and lanes of dust.
fn galaxy(e: vec3f) -> vec3f {
  // Rows of the rotation from equatorial (J2000) to galactic coordinates.
  let g = vec3f(
    dot(e, vec3f(-0.0548756, -0.8734371, -0.4838350)),
    dot(e, vec3f(0.4941094, -0.4448296, 0.7469822)),
    dot(e, vec3f(-0.8676661, -0.1980764, 0.4559838)));
  let inward = 0.5 + 0.5 * g.x;
  let b = g.z + 0.03 * (starFbm(g * 3.0 + 11.0, 2) - 0.5);
  let bulge = exp(-pow(sq(b / 0.14) + sq(acos(clamp(g.x, -1.0, 1.0)) / 0.36), 0.7));
  let thin = exp(-abs(b) / mix(0.045, 0.075, inward));
  let thick = exp(-abs(b) / 0.19);
  let clouds = smoothstep(0.28, 0.78, starFbm(g * 8.0, 7));
  let patches = smoothstep(0.35, 0.7, starFbm(g * 21.0 + 60.0, 5));
  var light = (thin * 0.6 + thick * 0.15) * mix(0.24, 1.0, sq(inward)) * mix(0.3, 1.4, clouds) * mix(0.75, 1.25, patches)
    + bulge * 0.85 * mix(0.7, 1.25, clouds);
  // The star clouds of Scutum, Sagittarius and Cygnus, and the darker stretch towards Orion.
  let along = atan2(g.y, g.x);
  light += 0.35 * exp(-sq((along - 0.47) / 0.09) - sq((b + 0.045) / 0.045));
  light += 0.4 * exp(-sq((along - 0.1) / 0.08) - sq((b + 0.07) / 0.05));
  light += 0.25 * exp(-sq((along - 1.3) / 0.16) - sq((b - 0.01) / 0.06));

  // Dust gathers in the plane, in threads that branch away from it.
  let bent = g + 0.045 * vec3f(starNoise(g * 8.0), starNoise(g * 8.0 + 5.0), starNoise(g * 8.0 + 9.0))
    + 0.012 * vec3f(starNoise(g * 31.0), starNoise(g * 31.0 + 5.0), starNoise(g * 31.0 + 9.0));
  let coarse = 1.0 - abs(starFbm(bent * vec3f(6.0, 6.0, 10.0) + 3.0, 8) - 0.5) * 5.5;
  let fine = 1.0 - abs(starFbm(bent * vec3f(17.0, 17.0, 26.0) + 31.0, 6) - 0.5) * 5.0;
  let knots = smoothstep(0.38, 0.68, starFbm(bent * 9.0 + 77.0, 7));
  let inner = smoothstep(-0.7, 0.45, g.x);
  // The Great Rift leaves the plane between Cygnus and Ophiuchus.
  let course = 0.012 + 0.03 * smoothstep(0.0, 0.5, along) * falloff(0.9, 1.5, along) + 0.045 * (starFbm(g * 4.0 + 21.0, 3) - 0.5);
  let rift = exp(-sq((b - course) / 0.03)) * inner;
  let dust = saturate(coarse) * 0.9 * exp(-sq(b / 0.085)) * mix(0.35, 1.0, inner)
    + saturate(fine) * 0.4 * exp(-sq(b / 0.12)) * inner
    + rift * mix(0.35, 1.7, knots);
  let clearing = exp(-dust * vec3f(1.25, 1.5, 1.85));

  let colour = mix(vec3f(0.84, 0.92, 1.1), vec3f(1.14, 0.98, 0.8), saturate(bulge * 1.0 + 0.3 * thin * inward));
  let nursery = pow(saturate(starFbm(g * 25.0 + 40.0, 4) * 2.4 - 1.42), 2.0) * exp(-sq(b / 0.035));
  // The glow of all that is farther, and of the dust between the planets.
  let faint = vec3f(0.0035, 0.004, 0.0055);
  // A film has more contrast than the sky.
  light = 1.15 * pow(light, 1.35);
  return light * colour * clearing * 0.34 + nursery * vec3f(0.3, 0.1, 0.15) + faint;
}

@compute @workgroup_size(8, 8)
fn bakeMilkyWay(@builtin(global_invocation_id) id: vec3u) {
  let texel = id.xy + bakeFrom.xy;
  let size = vec2f(textureDimensions(milkyWayOut));
  textureStore(milkyWayOut, texel, vec4f(galaxy(fromOctahedral((vec2f(texel) + 0.5) / size)), 1.0));
}
