# Cloud Flight

**[Fly it in your browser](https://fly.paulw.tokyo)**, on a computer or a phone. It needs WebGPU: a current browser on
a computer (Safari from macOS 26 on), Safari on iOS 26, or Chrome on Android 12 or later. Some phones have a graphics
chip that their browser does not offer it for, and the page then says so.

A small flight simulator over an endless archipelago, by day and by night, in one HTML file of 128 kB, compressed.
No engine, no textures, no models, no recordings: raw WebGPU and TypeScript make everything you see and hear while it
runs.

![Nine views from the simulator: a propeller aircraft banks in front of towering clouds at sunrise, a volcano below an aurora, the propeller aircraft over a reef, a yellow and red flying boat dropping its water between limestone towers, a small seaplane skimming over glowing water at night, a fighter and a bolt of lightning below the great storm, the view from its cockpit among evening clouds, the seaplane turning beside a lighthouse, and the flying boat filling its tanks on the open sea below tall clouds](docs/collage.webp)

## What makes it interesting

- **Clouds lit by a tiny neural network.** They are bright because light bounces inside them hundreds of times, far
  too much to simulate per frame. The first bounce is computed exactly, and a network of 482 parameters, trained on a
  path tracer in two minutes, adds the rest.
- **Flight out of physics, not rules.** Each aircraft is a handful of panels that meet the air at their own angle and
  speed, at least 240 times per second. Damping, stalls and spins follow, and the tests compare the method with
  published data of a Cessna 172. Hulls float, plane and skip over waves the same way.
- **A world without an end.** Every island, cloud and village follows from its coordinates alone, and is made as
  you fly.
- **Everything in 128 kB.** The build shortens the shaders to what the page can spell out again when it starts, and
  fails if the page for computers or the one for phones gets larger.

## The aircraft

- **Trainer**: a propeller aircraft for aerobatics.
- **Seaplane**: small, slow and nimble, with a quiet electric motor, modelled on the Icon A5.
- **Scooper**: a water bomber modelled on the Canadair CL-415. Skim the sea to fill its tanks with six tonnes, and
  let them go.
- **Fighter**: supersonic, with an afterburner and a head-up display.

Assist is on at first, and always on phones. It keeps the aircraft from stalling, ends dives above the water and
climbs over land. Turn it off, and the stick moves the control surfaces directly, except in the fighter, which keeps
its flight computer.

## What to look for

- **Land.** Waterfalls, atolls, volcanoes with lava and an ash plume, and limestone towers with an arch and a tunnel
  wide enough to fly through.
- **Life.** Harbour villages, lighthouses, freighters and tall ships; gulls, dolphins, rays and whales.
- **Night.** A day takes 13 minutes. After sunset, villages light up and the surf glows. Some nights have an aurora.
- **The great storm.** Choose "Storm" for the weather, and its wall stands 25 km ahead. Behind it are hail, a dark hall
  with waterspouts, and at the centre a calm eye.

## Controls

**Keyboard or Xbox controller:** the menu (M, or Menu on the controller) lists every control. Browsers see a
controller once you press a button on it. The address keeps your settings, so a sky can be bookmarked.

**Phone or tablet:** the stick appears under your left thumb. Under the right one are faster, slower, the view from
inside, and the afterburner or the water drop. Drag anywhere else to look around.

## Run it yourself

```sh
pnpm install    # needs Node 22.18 or later
pnpm dev        # http://localhost:5180, and /mobile.html for phones
pnpm check      # types, lint, tests
pnpm build      # dist/index.html and dist/mobile.html
```

[AGENTS.md](AGENTS.md) explains the code, the build, training and testing.

## Thanks to

[Darko Šupe's neural cloud shader](https://x.com/darkosupe/status/2136745562925867114) and Charles Grassi's
[Neural Shaders, Explained With Clouds](https://charlesgrassi.dev/blog/neural-volumetric-clouds/), which inspired it.
