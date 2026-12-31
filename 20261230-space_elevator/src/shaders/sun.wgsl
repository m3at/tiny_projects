// The disc of the sun, drawn at the resolution of the display, as it is far too bright to flicker by even a pixel.

var backdropImage: texture_2d<f32>;

struct SunVarying {
  @builtin(position) position: vec4f,
  // From the middle of the disc, in its radii.
  @location(0) offset: vec2f,
  @location(1) @interpolate(flat) light: vec3f,
}

@vertex
fn sunVertex(@builtin(vertex_index) vertex: u32) -> SunVarying {
  let corner = (vec2f(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0) * 1.3;
  let side = normalize(cross(frame.sun, frame.up));
  let p = frame.sun + (side * corner.x + cross(side, frame.sun) * corner.y) * SUN_RADIUS;
  var clip = project(p);
  // As far away as anything can be.
  clip.z = 1e-12 * clip.w;
  let through = lightReaching(frame.altitude * 1e-3, dot(frame.zenith, frame.sun));
  return SunVarying(clip, corner, through * frame.sunlight / (PI * sq(SUN_RADIUS)) * frame.exposure);
}

@fragment
fn sunFragment(in: SunVarying) -> @location(0) vec4f {
  let r = length(in.offset);
  let visible = textureLoad(backdropImage, vec2i(in.position.xy), 0).a;
  let limb = 0.4 + 0.6 * sqrt(max(1.0 - r * r, 0.0));
  let light = in.light * vec3f(1.0, 0.97, 0.92) * limb * visible * falloff(1.0 - fwidth(r), 1.0 + fwidth(r), r);
  // Within half floats, and still with its colour.
  return vec4f(light * min(1.0, 50000.0 / max(max(light.r, max(light.g, light.b)), 1e-6)), 0.0);
}
