// Bakes the shapes of the arches.

/// Metres to the rock at a point across, up and along.
fn carveArch(q: vec3f, shape: vec4f) -> f32 {
  let s = q.z / shape.z;
  // Water drips from the roof, which grows points where it does, and has undercut the walls.
  let drops = sin(q.x / 2.3 + 2.0 * sin(q.z / 5.1)) * sin(q.z / 1.9 + 2.0 * sin(q.x / 6.7)) + 0.6 * sin(q.x / 11.0 + 1.0) * sin(q.z / 8.0);
  let drip = 5.0 * sq(max(drops - 0.35, 0.0)) * smoothstep(0.1, 0.7, abs(s));
  let y = q.y + 5.0 * sin(q.x / 19.0 + 1.0) * sin(q.z / 23.0) + drip;
  let x = q.x - shape.w * s * s + 6.0 * sin(q.z / 27.0 + q.y / 31.0) + 2.5 * sin(q.z / 9.0 + 2.0 * sin(q.y / 13.0));
  let spring = 0.25 * shape.y;
  let ratio = shape.x / (shape.y - spring);
  let wide = shape.x * (1.0 + 0.16 * s * s) + 5.0 * falloff(1.0, 6.0, q.y);
  return (wide - length(vec2f(x, max(y - spring, 0.0) * ratio))) / max(ratio, 1.0);
}

@compute @workgroup_size(8, 8)
fn bakeArches(@builtin(global_invocation_id) at: vec3u) {
  let id = at + bakeFrom.xyz;
  let size = textureDimensions(volumeOut);
  let i = id.z * u32(ARCHES) / size.z;
  let middle = (vec3f(id) + 0.5) / vec3f(size) * vec3f(1.0, 1.0, f32(ARCHES)) - vec3f(0.5, 0.0, 0.5 + f32(i));
  let shape = archShape(i32(i));
  let q = middle * archExtent(i32(i)) * vec3f(2.0, 1.0, 2.0);
  let room = carveArch(q, shape);
  let slope = vec3f(
    carveArch(q + vec3f(1.0, 0.0, 0.0), shape),
    carveArch(q + vec3f(0.0, 1.0, 0.0), shape),
    carveArch(q + vec3f(0.0, 0.0, 1.0), shape)) - room;
  let steep = max(length(slope), 1e-3);
  textureStore(volumeOut, id, vec4f(room / max(steep, 1.0), slope / steep));
}
