# Working on Cloud Flight

What the code does and where, and what is easy to get wrong. [README.md](README.md) says what the simulator is.

## Before a commit

- `pnpm check` and `pnpm build` have to pass. The build fails once a page takes more than 128 kB with Brotli.
- After changing a shader, look at what `pnpm shot` and `pnpm shot --firefox` draw, as their WGSL compilers accept
  slightly different code. After touching anything that phones use, run `pnpm safari` as well.
- Try the built pages too, as the build renames and drops things that the dev server does not: `pnpm build`,
  `pnpm preview`, then `pnpm safari http://localhost:4173/mobile.html`. `pnpm shot` and `pnpm tour` need the dev server.

## Map

| Where                             | What                                                                             |
| --------------------------------- | -------------------------------------------------------------------------------- |
| `src/desktop.ts`, `src/mobile.ts` | The two pages. Each hands its controls, menu and words to `game.ts`              |
| `src/game.ts`                     | The loop, and everything else that the pages share                               |
| `src/app`                         | Input, menus, camera, sound, settings, and the resolution that adapts to the GPU |
| `src/sim`                         | Flight, water and assist, without a browser or a GPU                             |
| `src/render`                      | What is drawn, where and when. Start reading at `renderer.ts`                    |
| `src/shaders`                     | WGSL, joined into programs by `index.ts`                                         |
| `src/cockpit`                     | Displays and instruments, drawn as strokes                                       |
| `src/gpu`                         | Thin helpers around WebGPU                                                       |
| `src/model`                       | The scattering network and its weights                                           |
| `tools`                           | Build, training, screenshots and timings                                         |

## How a frame is made

`src/render/renderer.ts` runs these passes in order.

1. **Cloud field** (`cloud_generate.wgsl`). Cumulus are placed as clusters of turrets on flat bases,
   lined up along the wind, and stored as signed distances in a toroidal clipmap: five nested volumes
   around the camera, refreshed brick by brick as it moves. A second volume holds optical depth
   towards the sun, zenith and ground.
2. **Terrain** (`terrain_generate.wgsl`). Islands use the same scheme in 2D. Which one lies where follows from
   the coordinates alone, on the GPU (`islands.wgsl`) as on the CPU (`islands.ts`). The two
   mirror each other, as do `hash.wgsl` and `hash.ts`, so change them together. A height per point can't
   describe an arch, so those are baked separately (`arches.wgsl`).
3. **Atmosphere** (`atmosphere_luts.wgsl`). Hillaire's sky model. Haze is shadowed by the clouds.
4. **Ocean** (`ocean_waves.wgsl`). Three FFT cascades. Waves too small for a pixel become glitter
   statistics. Low over the water they are a relief that rays march through (`castSea`), and a second, small
   image of the aircraft from below the water is what they mirror.
5. **Surface** (`surface.wgsl`). Sky by day and night (`night_sky.wgsl`), high clouds, islands and water at
   internal resolution, with surf (`surf.wgsl`), the aircraft's shadow (`airframe.wgsl`) and its wake
   (`wake.wgsl`). Code for arches and lava slows down even the pixels that show neither, so a second
   version without it draws the rest of the image (`regions.ts`). High up, a third one leaves out the
   fine detail of the sea, too.
6. **Clouds** (`cloud_march.wgsl`, `cloud_resolve.wgsl`). Sphere-traced and marched at half
   resolution, then accumulated over time into a full-resolution image. The aircraft leaves a tunnel
   in them (`cloud_wake.wgsl`). The ash plume (`ash.wgsl`) and the great storm (`tempest_march.wgsl`) have
   passes of their own. The storm is baked once around its axis, so it can turn at no cost.
7. **Aircraft and post** (`aircraft.wgsl`, `post.wgsl`, `glare.ts`). The aircraft, its contrails
   (`contrails.wgsl`), the spray of a low pass (`spray.wgsl`) and the water that a hull throws up or the
   tanks let go (`splash.wgsl`) are drawn with MSAA at display resolution, followed by bloom, eye
   adaptation and AgX. The skin of the aircraft mirrors a small panorama of sky, clouds and sea
   (`reflections.wgsl`), of which a few rows are redrawn per frame. Rain, lightning, rainbows and
   glories (`phenomena.wgsl`, `storm.ts`) are laid over the clouds while accumulating the scene. Drawn
   together with the aircraft are trees, which `scatter.wgsl` plants; villages, boats and animals, which
   `population.ts` places (`world.wgsl`); and the glow of lamps (`glow.wgsl`).
8. **Cockpit** (`cockpit.wgsl`). `src/cockpit` draws the displays as strokes, letters included. In the
   fighter they become light on a glass that is fixed to the nose (`hud.wgsl`). In the others they
   become paint and hands on a panel that is bent around the pilot (`panel.wgsl`).

Firefox compiles pipelines one after another, so load time is the sum of them all. `reflect.ts`
strips each shader down to what its entry point uses. Most of what it takes to compile a small pipeline
goes into the kinds of textures it uses, so small kernels share one (`computeKernels`). Whatever the
first image can do without compiles after it (`Renderer.complete`). That holds up every frame, so on a
computer the flight begins when it is over: at once, unless the browser has never seen the shaders. Phones
compile what is not in view at first during the flight.

## How it flies

`src/sim/flight.ts` runs at least 240 times per second.

- **Forces** (`aerodynamics.ts`). The aircraft is a handful of wing, tail and body panels
  (`airframe.ts`). Each one meets the air at its own angle and speed, so damping, stalls and spins
  need no rules of their own. Lift blends into that of a flat plate past the stall, after
  [Khan and Nahon](https://www.semanticscholar.org/paper/Real-time-modeling-of-agile-fixed-wing-UAV-Khan-Nahon/8291b982a4140da5549026060a676b27c2bd6116).
  The tests compare the method with the
  [published derivatives of a Cessna 172](https://groups.google.com/g/sci.aeronautics/c/69ECYNDKIJA).
- **Water** (`hull.ts`). The bottom of a hull is a handful of patches as well. Each one is pushed by the
  water that it displaces and by the water that it deflects, so floating, planing and skipping over waves
  follow. The height of the sea is read back from the GPU, and a beach is a plane that rubs.
- **Flight computer** (`control.ts`). [Incremental dynamic inversion](https://arxiv.org/pdf/1802.00714):
  it measures how the aircraft is turning, and moves the surfaces by what is missing.
- **Assist** (`assist.ts`) adjusts what the stick asks for, and pushes a little where the air is too
  slow for the control surfaces. `afloat.ts` does the same on the water, and works the tanks.
- **Weather** (`Tempest.conditions`). The great storm shakes the aircraft, and lifts or sinks the air it
  flies in.

Thunder (`storm.ts`, `audio.ts`) leaves every part of a lightning channel at the speed of sound, and is
heard when it passes the camera. So it comes seconds after the flash, rolls for as long as the channel is
wide, and never catches a fighter that flies away from it faster than sound.

### Assist

With assist on, the stick asks for roll rate and load factor, and the flight computer stays within what the wing can
do. Letting go holds the bank and the flight path, a climb included. Beyond that:

- Wings and flight path that are nearly level become level.
- Too slow to fly, it adds power, lowers the nose, and levels out again. Pulling ends that once there is speed for it.
- A dive ends in skimming the water, and the aircraft climbs over land ahead. Let go, it turns away gently from land
  too steep for its engine.
- The two that float land when they come in low with little power. With room in its tanks, the scooper comes down at
  any throttle.

With assist off, the fighter keeps its flight computer, but a full pull on a controller takes it beyond the stall.
The others trim themselves when the stick is let go. On phones, assist is always on, and a thumb to the side asks for
a bank instead of a roll rate (`steering.ts`).

## Phones

- **One submission may not take long.** Drivers give up after some two seconds, and Safari after three, waiting
  included. Whatever is baked at the start is submitted in small parts (`work.ts`).
- **Memory is short.** iOS ends pages that take too much, and textures add up to some 280 MB already. Safari frees a
  destroyed texture only once the garbage collector has found every bind group that it was in, so call `forgetGroups`
  after replacing textures.
- **Frames.** `quality.ts` holds the number of pixels, and `auto-detail.ts` lowers it when frames are late. Browsers
  that save power show 30 frames per second at any resolution, which it tells apart. If the lowest resolution is not
  enough, the flight goes on with `lighter`.
- **A lost device.** The page loads again and starts over with `lighter`, once per tab; the next time, it tells.
- **Leaving the page.** The system may take the GPU away meanwhile. The page then loads again when it is back.
- **Always on its side.** `touch.css` turns the page on an upright screen, so pointers need `onPage`.
- **Safari** has no `requestIdleCallback`, and sends no clicks to what is not a button.

`pnpm safari` opens a page in the engine of Safari on macOS, prints its errors, and takes a picture:

```sh
pnpm safari http://localhost:5180/mobile.html 8 shots/safari.png
```

It turns WebGPU on, which Safari itself only does from macOS 26 on. The phone page waits at "Tap to fly"; `EVAL` runs
a script from there, such as `EVAL='document.getElementById("loading").click()'`.

To try a real phone, note that browsers offer WebGPU to secure pages only. For Android by USB,
`adb reverse tcp:5180 tcp:5180` makes the dev server its own `localhost`.

## Screenshots and timings

With the dev server running:

```sh
pnpm shot dusk '{"y":1100,"yaw":0.8,"sunHeight":0.05}'
pnpm shot --firefox noon '{"sunHeight":1.2,"aircraft":14}'
```

Images go to `shots/`, and GPU time per pass is printed. `src/app/dev-tools.ts` lists the parameters. `pnpm tour`
flies through the most demanding places in Firefox and counts late frames, with `--inside` from the cockpit.

Both expect the browsers in `/Applications`. Only `pnpm shot` in Chrome is headless; the rest open a window, which
Firefox needs for WebGPU.

## The scattering network

For each lit sample, the network (24 inputs, two hidden layers of 12) gives the multiply scattered sunlight, and how
much of the ambient light comes from the sky. Its inputs describe nearby cloud density at several radii, around the
point, towards the sun and along the view ray. `scattering.wgsl` defines them.

```sh
pnpm train
```

This path-traces ground truth on the GPU in Node, through the app's own cloud shaders, and then fits the network with
PyTorch (needs [uv](https://docs.astral.sh/uv/)). It takes about two minutes and rewrites `src/model/weights.json`.
Rerun it after changing cloud shapes, `EXTINCTION`, the phase function or the inputs, since the weights are only valid
for what they were trained on.

## The build

`tools/single-page.ts` puts styles and script into the page. `tools/wgsl.ts` strips the shaders, works values that
are used once into the code around them, and gives everything short names. It then leaves out what the page can put
back by itself when it starts (`src/shaders/expand.ts`): the names of variables where they are declared, and frequent
words of WGSL, which become capitals. The dev server and the tests use the plain shaders.

`tools/names.ts` gives short names to the properties of objects. It leaves alone what the page and
`src/app/settings.ts` mention, anything in quotes that is not a row of words, and the names in TypeScript's libraries,
but of the DOM only the interfaces that `FAMILIAR` matches. Any other one, such as `Geolocation`, works in the dev
server and breaks in the built page until you add it there. Where a script looks a name up as text, give it a string
of its own, and do not turn the keys of an object outside `settings.ts` into text. Reach a browser function that
TypeScript does not know through a string: `Reflect.get(screen.orientation, 'lock')`. Entry points of shaders are
shortened even in quotes.

## Deploying

Put `dist/index.html` and `dist/mobile.html` next to each other on any static host that serves HTTPS and compresses
text, best with Brotli. On a device without a mouse, the first sends its visitor on to the second.

To save phones that detour, a server can pick the file itself, in nginx with a `map` of the request's
`Sec-CH-UA-Mobile` and `Sec-CH-UA-Platform` headers, or `User-Agent` for browsers that do not send them. Add those to
`Vary`, so that no cache mixes the pages up. iPads cannot be told from computers that way, so `mobile.html` has to be
there under its name as well.
