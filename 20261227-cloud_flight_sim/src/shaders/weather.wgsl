// Rain and waterspouts in front of the clouds and behind them, for `accumulate` to lay over the rest. They are
// soft enough for the resolution of the clouds.

@group(0) @binding(40) var surfaceDistance: texture_2d<f32>;
@group(0) @binding(41) var<storage, read> ambient: Ambient;
@group(0) @binding(61) var resolvedClouds: texture_2d<f32>;
@group(0) @binding(62) var resolvedDistance: texture_2d<f32>;

struct WeatherOutput {
  @location(0) front: vec4f,
  @location(1) behind: vec4f,
}

@fragment
fn drawWeather(in: FullscreenVarying) -> WeatherOutput {
  let texel = vec2u(in.uv * frame.size);
  let dir = viewRay(in.uv);
  let surfaceAt = textureLoad(surfaceDistance, texel, 0).r;
  let cloudAt = textureLoad(resolvedDistance, texel, 0).r;
  let through = textureLoad(resolvedClouds, texel, 0).a;
  var weather = rain(in.uv, dir, select(surfaceAt, min(surfaceAt, cloudAt), through < 0.01), cloudAt);
  if (phenomena.spoutCount > 0u) { weather = waterspouts(weather, in.uv, dir, surfaceAt, cloudAt, dither(in.position.xy, frame.index)); }
  return WeatherOutput(weather.front, weather.behind);
}
