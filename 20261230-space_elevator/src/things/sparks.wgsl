// Satellites that pass: points that glint in the sun.

struct Spark {
  // Relative to the camera.
  p: vec3f,
  // Radiance as if it filled a pixel.
  glint: f32,
}
var<storage, read> sparkList: array<Spark>;

struct SparkVarying {
  @builtin(position) position: vec4f,
  @location(0) at: vec2f,
  @location(1) @interpolate(flat, either) glint: f32,
}

@vertex
fn sparkVertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) i: u32) -> SparkVarying {
  let spark = sparkList[i];
  let corner = vec2f(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
  var position = project(spark.p);
  position = vec4f(position.xy + corner * 2.5 * 2.0 / frame.displaySize * position.w, position.zw);
  // Those that are not there have no direction either.
  if (spark.glint == 0.0) { position = vec4f(0.0, 0.0, 2.0, 1.0); }
  return SparkVarying(position, corner * 2.5, spark.glint);
}

@fragment
fn sparkFragment(v: SparkVarying) -> @location(0) vec4f {
  let light = v.glint * frame.exposure;
  return vec4f(vec3f(1.0, 0.95, 0.86) * light / (1.0 + light / 4.0) * exp(-dot(v.at, v.at) / 0.9), 0.0);
}
