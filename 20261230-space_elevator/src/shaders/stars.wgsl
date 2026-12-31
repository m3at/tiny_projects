// Stars as points, drawn over the backdrop, which knows in its alpha how much of space shows at a pixel.

// Direction (equatorial) times illuminance, and the colour index B-V.
var<storage, read> starList: array<vec4f>;
var backdropImage: texture_2d<f32>;

struct StarVarying {
  @builtin(position) position: vec4f,
  @location(0) offset: vec2f,
  @location(1) @interpolate(flat) light: vec3f,
}

@vertex
fn starVertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) index: u32) -> StarVarying {
  let star = starList[index];
  let light = length(star.xyz);
  let e = star.xyz / light;
  let dir = frame.vernal * e.x + frame.quarter * e.y + vec3f(0.0, 0.0, -1.0) * e.z;
  var out: StarVarying;
  let clip = project(dir);
  out.position = vec4f(2.0, 2.0, 0.0, 1.0);
  if (clip.w <= 0.0 || any(abs(clip.xy) > vec2f(clip.w * 1.01))) { return out; }
  let ndc = clip.xy / clip.w;
  let uv = ndc * vec2f(0.5, -0.5) + 0.5;
  let visible = textureSampleLevel(backdropImage, linearClamp, uv, 0.0).a;
  // Radiance of a spot of about one pixel. Brighter stars are not larger, but the eye takes them to be.
  let radiance = light / sq(frame.pixelAngle) * frame.exposure * visible;
  if (radiance < 0.002) { return out; }
  let bright = saturate(log2(1.0 + radiance) / 9.0);
  let radius = mix(1.25, 3.4, bright);
  let corner = vec2f(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
  out.position = vec4f(ndc + corner * radius * 2.0 / frame.displaySize, 1e-12, 1.0);
  out.offset = corner * radius;
  // Rough black-body tint, gently strengthened.
  let bv = star.w;
  let tint = mix(mix(vec3f(0.62, 0.78, 1.25), vec3f(1.0, 0.98, 0.94), saturate((bv + 0.3) / 0.7)), vec3f(1.3, 0.8, 0.48), saturate((bv - 0.4) / 1.3));
  out.light = tint * radiance;
  return out;
}

@fragment
fn starFragment(in: StarVarying) -> @location(0) vec4f {
  let r2 = dot(in.offset, in.offset);
  // Compressed, so that Sirius glows without blinding.
  let light = in.light / (1.0 + 0.02 * luminance(in.light));
  return vec4f(light * exp(-r2 * 1.5) * 1.3, 0.0);
}
