// One thing in the world. The same memory is written by scatter.wgsl and read as vertex attributes by
// world.wgsl.

struct Instance {
  // Relative to the camera.
  position: vec3f,
  scale: f32,
  // Orientation as a quaternion.
  turn: vec4f,
  // Square roots of colours, whose fourth component is random.
  tint: u32,
  accent: u32,
  // Share of the direct light that arrives, plus twice the mask of the samples of a pixel that this version
  // of a mesh may fill while it gives way to another.
  shade: f32,
  // Phase of whatever moves about it.
  phase: f32,
}

/// Metres to where a tree of usual size loses its shadow, which moonlight hardly lets anyone see.
fn shadowSight() -> f32 { return mix(540.0, 270.0, frame.night); }
