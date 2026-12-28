// Eye adaptation: nudges the exposure towards the brightness of what fills the view.

@group(0) @binding(64) var bloomSource: texture_2d<f32>;
@group(0) @binding(68) var<storage, read_write> adaptation: f32;

@compute @workgroup_size(1)
fn adapt() {
  let size = vec2f(textureDimensions(bloomSource));
  var sum = 0.0;
  var total = 0.0;
  for (var y = 0; y < 12; y++) {
    for (var x = 0; x < 16; x++) {
      let uv = (vec2f(f32(x), f32(y)) + 0.5) / vec2f(16.0, 12.0);
      let centred = uv - vec2f(0.5, 0.45);
      let w = exp(-5.0 * dot(centred, centred));
      let c = textureLoad(bloomSource, vec2u(uv * size), 0).rgb;
      sum += w * log2(max(luminance(c) * frame.exposure, 1e-3));
      total += w;
    }
  }
  // Correct only part of the difference, so bright scenes still feel bright.
  let wanted = clamp(exp2((-0.95 - sum / total) * 0.45), 0.6, 1.5);
  // Lightning is over before an eye could follow.
  let speed = select(1.0 - exp(-frame.dt * 1.8), 0.0, frame.flash.w > 0.0);
  adaptation = select(mix(adaptation, wanted, speed), wanted, frame.reset == 1.0 || adaptation <= 0.0);
}
