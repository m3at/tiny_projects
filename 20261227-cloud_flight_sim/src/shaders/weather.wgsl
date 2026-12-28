// Rain and waterspouts in front of the clouds and behind them, for `accumulate` to lay over the rest. They are
// soft enough for the resolution of the clouds.

var<storage, read> ambient: Ambient;

struct WeatherOutput {
  @location(0) front: vec4f,
  @location(1) behind: vec4f,
}

@fragment
fn drawWeather(in: FullscreenVarying) -> WeatherOutput {
  let texel = texelAt(in.uv);
  let dir = viewRay(in.uv);
  let surfaceAt = textureLoad(surfaceDistance, texel, 0).r;
  let cloudAt = textureLoad(resolvedDistance, texel, 0).r;
  let through = textureLoad(resolvedClouds, texel, 0).a;
  var weather = rain(in.uv, dir, select(surfaceAt, min(surfaceAt, cloudAt), through < 0.01), cloudAt);
  if (phenomena.spoutCount > 0u) { weather = waterspouts(weather, in.uv, dir, surfaceAt, cloudAt, dither(in.position.xy, frame.index)); }
  return WeatherOutput(weather.front, weather.behind);
}
