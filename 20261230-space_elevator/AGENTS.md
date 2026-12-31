# Working on The Thread

What the code does and where, and what is easy to get wrong. [README.md](README.md) says what the journey is, and
[DESIGN.md](DESIGN.md) its premise, units and coordinates; read that first.

## Before a commit

- `pnpm check` and `pnpm build` have to pass.
- Look at what you changed in the film's own frames: `node tools/sheet.ts [scene ...]`.
- Firefox is the first target. Its WGSL compiler is stricter than Chrome's, and compiles pipelines one after another,
  so load time is the sum of them all. `node tools/shot.ts --firefox` opens a window, as it has no graphics card without.

## Map

| Where             | What                                                                                                |
| ----------------- | --------------------------------------------------------------------------------------------------- |
| `src/main.ts`     | Loads, then runs the loop                                                                           |
| `src/film`        | The scenes (`shots.ts`), the free camera, and `journey.ts`, which decides what the next image shows |
| `src/sim`         | Weight, the climber's timetable, sun and moon, the pendulum: no browser, no GPU                     |
| `src/renderer.ts` | All passes of an image, in order                                                                    |
| `src/world.ts`    | What an image depends on. `earth` and `things` see nothing else of the film                         |
| `src/earth`       | Everything natural                                                                                  |
| `src/things`      | Everything built                                                                                    |
| `src/shaders`     | The frame uniform, stars, moon, sun, accumulation over time, display transform                      |
| `src/app`         | Controls, words, sound, exposure, resolution                                                        |
| `src/gpu`         | Thin helpers around WebGPU. Bindings go by the names of WGSL variables                              |

## How an image is made

1. The Earth prepares its tables and clouds (`earth.prepare`).
2. `backdrop` traces one ray per pixel through everything natural, at a lower resolution that follows the speed of the
   graphics card (`quality.ts`). Its alpha says how much of space shows through.
3. The same shader draws a small panorama around the camera, one face per image. Blurred, it is what things mirror and
   what lights them (`surroundings.wgsl`). It holds radiance times exposure, or nights would round to black.
4. `accumulate` averages the backdrop over time at the resolution of the display.
5. In one pass with 4x MSAA: backdrop, stars, the disc of the sun, then all things.
6. Bloom, exposure (`exposure.ts` reads a histogram back), AgX, the sun's glare, grain, and the dissolve from the scene
   before.

Shaders write radiance times `frame.exposure`. Sunlight has an illuminance of 10, and that of a full moon is 400,000
times less.

## The film

A scene in `shots.ts` is a function from its progress to a camera, plus the days it covers. The altitude of the climber
follows from the day alone (`climb.ts`), so a scene can not cheat. The tests make sure that time never runs backwards
between scenes and that the camera stays above the sea, which at 150 km from the tether lies 1.8 km lower than the
plane it stands on.

`World.soon` announces the next scene three seconds ahead, so that its weather is ready at the cut. Visitors may jump at
any moment, though, and then all of it is made at once.

## The Earth

- **Baked once:** tables of the air, noise, the ground (five nested maps, relief and lamps on the first three), and single
  clouds within 300 km.
- **For every image:** the weather (two maps that cross-fade, one of their tiles per image), clouds as volumes within 57 km,
  their light, waves below 40 km, and the backdrop.
- **Clouds** are volumes nearby (`cumulus*`), then a march through the weather maps (`clouds.wgsl`), and small ones by day
  domes on a plane (`fleece.wgsl`). `fair_weather.wgsl` is the law they share. `heroes.ts` places those that scenes
  were composed with, and the sky changes at 05:33, which only a cut may show.
- **Maps** are azimuthal equidistant around the anchor, in km, x east and y north, while the site frame has +z south.
- **Repacking the geography:** unpack the Natural Earth 10 m folders (`ne_10m_*`) into one directory, then
  `node tools/geography/pack.ts <directory>` writes `assets/earth/geography.bin`.

What goes wrong easily:

- Sizes of maps must divide into tiles and workgroups (tested).
- Noise finer than a pixel needs its mip level (`noiseLevel`), or it sparkles. Warps stronger than their own wavelength
  fold into wood grain.
- Multiple scattering needs all its rounds. The usual shortcut turns deep twilight olive.
- Firefox reports finished work about every 100 ms, so never wait for single submissions.

## The things

- `things.ts` conducts, `scenery.ts` says what stands where, `placer.ts` culls and picks the detail, and `shadows.ts` keeps
  two maps.
- Ribbon, petals and streaks on the sea are made in shaders. All else comes from `assets/things/*.bin`: gzip, a JSON header
  and planes of bytes, with light baked per vertex. Parts named `x~` are coarse twins for distance and shadows.
- **Rebuilding:** git does not keep the models, and page, tests and build need them. `pnpm models` makes all four with
  Blender 5. For a single one, run `blender --background --python tools/blender/<climber|port|station|space>.py`, which
  takes about a minute. For a preview, add `-- view=a,b to=<folder>`.

What goes wrong easily:

- `MATERIALS` in `kit.py` and the constants in `surfaces.wgsl` share one order (tested).
- Anything thinner than about 5 cm has to be a `wire` or a `filament`, or it twinkles.
- Interpolate only what is affine in space, and compute the width of a pixel per fragment.
- A WGSL local with the name of a function pulls in that function's bindings.
- Small triangles are costly in Firefox.

## Tools

With `pnpm dev` running, both use Chrome without a window:

```sh
node tools/sheet.ts --at 0.1,0.5,0.9 night eclipse        # moments of scenes side by side, all without names
node tools/shot.ts noon '{"eye":[30,5,60],"days":0.5}'    # any place and time, with GPU timings; see dev-tools.ts
```

`pnpm safari` opens the page in Safari's engine, prints its errors and takes a picture. It turns WebGPU on, which Safari
itself only does from macOS 26 on.

Compare timings only from runs in which bloom takes equally long, as graphics cards change their clock.

Images go to `shots/`, which git ignores. The dev server does not reload pages by itself.
