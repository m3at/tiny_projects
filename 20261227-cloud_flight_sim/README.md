# Cloud Flight

A small flight simulator over an endless procedural archipelago, by day and by night, built around
real-time volumetric clouds whose light scattering comes from a 482-parameter neural network. Raw WebGPU
and TypeScript in one HTML file, 128 kB with Brotli, for computers and phones. Tuned in Firefox on Apple silicon.

![Nine views from the simulator: a propeller aircraft banks in front of towering clouds at sunrise, a volcano below an aurora, the propeller aircraft over a reef, a yellow and red flying boat dropping its water between limestone towers, a small seaplane skimming over glowing water at night, a fighter and a bolt of lightning below the great storm, the view from its cockpit among evening clouds, the seaplane turning beside a lighthouse, and the flying boat filling its tanks on the open sea below tall clouds](docs/collage.webp)

Inspired by [Darko Šupe's neural cloud shader](https://x.com/darkosupe/status/2136745562925867114)
and Charles Grassi's [Neural Shaders, Explained With Clouds](https://charlesgrassi.dev/blog/neural-volumetric-clouds/).

## Run

```sh
pnpm install    # needs Node 22.18 or later
pnpm dev        # http://localhost:5180, and /mobile.html for phones
pnpm check      # types, lint, tests
pnpm build
```

The menu (M, or Menu on a controller) lists every control and holds the settings. The page's address
keeps them, so a sky can be bookmarked.

There are four aircraft (F, or X on a controller, takes the next one):

- **Trainer**, a propeller aircraft for aerobatics.
- **Seaplane**, modelled on the Icon A5: small, slow and nimble, with a quiet electric motor.
- **Scooper**, modelled on the Canadair CL-415 water bomber: large and unhurried, with six tonnes of water.
- **Fighter**, supersonic.

With assist on, the stick asks for roll rate and load factor, and the flight computer stays within what the
wing can do. Letting go holds the bank and the flight path, a climb included. Beyond that, assist does this:

- Wings and flight path that are nearly level become level.
- Too slow to fly, it adds power, lowers the nose, and levels out again. Pulling ends that once there is speed for it.
- A dive ends in skimming the water, and the aircraft climbs over land ahead. Let go, it turns away gently from
  land too steep for its engine.
- The two that float land when they come in low with little power, keep their wings level on the water, and leave it
  gently.

With assist off, the stick moves the control surfaces directly, so aircraft stall and spin. The
fighter keeps its flight computer, but a full pull on a controller takes it beyond the stall. The others trim
themselves when the stick is let go.

An idling engine slows every aircraft down within seconds, and holding "slower" adds the airbrake.

The fighter's throttle ends at full power; a double tap on "faster" lights the afterburner, and
"slower" or another double tap puts it out. The view from inside (C, or Y on a controller) has a head-up
display in the fighter and instruments in the others, each with a panel of its own.

### On the water

- **Land.** Close to the sea, idle, or hold the nose down with the throttle below 90%. With room in its tanks, the
  scooper comes down at any throttle. The hull survives a firm landing, but not a dive, a steep bank or a
  wingtip in the water.
- **Taxi.** Roll and rudder steer, and holding "slower" reverses the propellers. Going slowly, the hull slides
  up a beach, too.
- **Scoop.** The scooper fills its tanks by itself while it skims over the water at 90 to 200 km/h, in about
  ten seconds. A rough sea takes longer.
- **Take off.** Full power, and pull.
- **Drop.** Hold G, or press RB twice on a controller. The load is a third of the scooper's weight, so it leaps up.

### What to look for

- **Land.** Mountains with waterfalls, atolls, volcanoes with lava and an ash plume, and clusters of
  limestone towers, each with an arch and a tunnel wide enough to fly through.
- **Life.** Harbour villages with boats and a lighthouse; freighters and tall ships; gulls, dolphins, rays and
  whales.
- **Night.** A day takes 13 minutes, unless you stop the clock. After sunset, villages light up and the surf
  glows. Some nights have an aurora or noctilucent clouds.
- **The great storm.** Choosing "Storm" puts its wall 25 km ahead. Inside are rough air, hail, a dark hall
  with waterspouts, and at the centre a calm eye.

### Controller

Connect an Xbox controller and press any button; browsers hide it until then.

macOS hides a wired Xbox One controller from Firefox, which reads raw HID devices, unless Firefox asks
for the emulated Xbox 360 one. Tell it to once, then quit and reopen Firefox:

```sh
defaults write org.mozilla.firefox GCSyntheticDevice -bool true   # undo: defaults delete org.mozilla.firefox GCSyntheticDevice
```

### On a phone or tablet

`mobile.html` is the same flight for two thumbs. The first tap starts it, and fills the screen where the browser
allows it. The page always lies on its side: on an upright screen, `touch.css` turns it by 90 degrees, so turning
the phone with its top to the left is enough, even if the screen does not follow.

- **Left thumb.** The stick appears where the thumb lands. Sideways asks for a bank, not for a roll rate: the
  further the thumb, the steeper the turn, and letting go levels the wings. Up and down is the nose, as on a
  controller, so a full pull still loops the trainer and the fighter.
- **Right thumb.** Faster, slower, the other view, and the afterburner or the water drop. The arc beside
  them is the throttle, with the airbrake below it and the afterburner above. The drop fills up with the tanks: tap
  to let everything go, or hold for a part.
- **Anywhere else.** Drag to look around.

Assist is always on. The button in the corner opens the menu and pauses, and so does leaving the page.

Browsers offer WebGPU only to secure pages, and `localhost` is one. For an Android phone connected by USB,
`adb reverse tcp:5180 tcp:5180` makes the dev server its own.

## How a frame is made

`index.html` starts `src/desktop.ts` and `mobile.html` starts `src/mobile.ts`. Each hands its controls, menu and
words to `src/game.ts`, which holds everything that they share. `src/app/steering.ts` turns the thumb into a bank.

`src/render/renderer.ts` is the place to start reading; it runs these passes in order.

1. **Cloud field** (`cloud_generate.wgsl`). Cumulus are placed as clusters of turrets on flat bases,
   lined up along the wind, and stored as signed distances in a toroidal clipmap: five nested volumes
   around the camera, refreshed brick by brick as it moves. A second volume holds optical depth
   towards the sun, zenith and ground.
2. **Terrain** (`terrain_generate.wgsl`). Islands use the same scheme in 2D. Which one lies where follows from
   the coordinates alone, on the GPU (`islands.wgsl`) as on the CPU (`islands.ts`). A height per point can't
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

`quality.ts` says what phones do differently: fewer pixels, a coarser haze, and slower updates of what
changes slowly. Their drivers give up on work that keeps the GPU busy for some two seconds, so whatever is baked at
the start reaches it in small parts. A phone that loses its graphics device nevertheless starts again once,
with less.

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

## The scattering network

Clouds are bright because light bounces inside them hundreds of times, which is far too slow to
simulate per frame. For each lit sample the renderer computes the first bounce exactly and asks the
network (24 inputs, two hidden layers of 12) for the rest: multiply scattered sunlight, and how much
of the ambient light comes from the sky. Its inputs describe nearby cloud density at several radii,
around the point, towards the sun and along the view ray. `scattering.wgsl` defines them.

```sh
pnpm train
```

This path-traces ground truth on the GPU in Node, through the app's own cloud shaders, and then fits
the network with PyTorch (needs [uv](https://docs.astral.sh/uv/)). It takes about two minutes and
rewrites `src/model/weights.json`. Rerun it after changing cloud shapes, `EXTINCTION`, the phase
function or the inputs, since the weights are only valid for what they were trained on.

## Deploying

```sh
pnpm build
```

This writes `dist/index.html` and `dist/mobile.html`, each the whole app without any other file, and prints
their sizes. Put them on any static host that serves HTTPS, which browsers require for WebGPU, and compresses
text, best with Brotli: the build fails once either page takes more than 128 kB that way. To try them first, run
`pnpm preview`.

One address can serve both. In nginx, a `map` picks the file by the request's `Sec-CH-UA-Mobile` and
`Sec-CH-UA-Platform` headers, or by `User-Agent` for browsers that do not send them. Add those headers to `Vary`, so
that no cache mixes the pages up.

`tools/single-page.ts` puts styles and script into the page. `tools/wgsl.ts` strips the shaders, works values
that are used once into the code around them, and gives everything short names. It then leaves out what the page
can put back by itself when it starts (`src/shaders/expand.ts`): the names of variables where they are declared,
and frequent words of WGSL, which become capitals. The dev server and the tests use the plain shaders.

`tools/names.ts` gives short names to the properties of objects, and leaves alone what the web or the page mentions,
or anything in quotes that is not a row of words. So where a script looks a name up as text, give it a string of its
own, and never turn the keys of an object into text. Entry points of shaders are shortened even in quotes.

## Screenshots and timings

With the dev server running:

```sh
pnpm shot dusk '{"y":1100,"yaw":0.8,"sunHeight":0.05}'
pnpm shot --firefox noon '{"sunHeight":1.2,"aircraft":14}'
```

Images go to `shots/`, and GPU time per pass is printed. `src/app/dev-tools.ts` lists the parameters.

`pnpm tour` flies through the most demanding places in Firefox and counts the frames that came late, with
`--inside` from the cockpit.
Both expect the browsers in `/Applications`, as on macOS. `pnpm shot` runs Chrome headless; Firefox has no WebGPU
adapter in headless mode, so it opens a window. Check
shader changes in both, as their WGSL compilers accept slightly different code.
