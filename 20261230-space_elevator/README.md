# The Thread

A quiet ride up a space elevator, from the sea to geostationary orbit, in your browser. Twelve minutes, guided, with
the freedom to look around, to leave the film and fly on your own, and to choose the height and the hour.

It needs WebGPU: a current Firefox or Chrome on a computer, or Safari from macOS 26 on.

![Nine scenes: a lit lattice tower on the sea before dawn; the climber rising between violet clouds; its solar petals opening above the blue edge of the Earth; atolls from 200 km; the petals glowing in front of a sunrise in space; a child at the window above the lights of India, with a shooting star below; the child's drawing of the climber drifting in front of the Earth; the station from above; and the Earth during an eclipse, a ring of fire around the night](docs/collage.webp)

## What you see is what would happen

Little is explained on the way. This is what the pictures are made of.

- **The golden thread.** The Earth's shadow reaches far into space, so the upper part of the ribbon is in the sun while the
  sea is still in the night. All night the lit end creeps down, the last 230 km in the final hour before sunrise, reddened by
  the air that its light has grazed.
- **Where and when.** The anchor floats on the equator at 73.5° E, in the Maldives' Equatorial Channel: no cyclones,
  and close to one of the two places above which satellites in geostationary orbit stay by themselves. The ride begins on
  13 March 2076. Sun, moon and 7,000 stars are where they will be that week (fainter stars are made up).
- **Rose clouds.** The sun has not reached them yet. Their crowns are lit by the arch of the twilight, which is rose
  towards the dawn and grows stronger with height.
- **The ribbon.** One metre wide, thinner than a hair, 96,000 km long, from layers of flawless graphene. That is what
  current studies hope for; nobody can make it yet.
- **The climber.** Opposed wheels pinch the ribbon. Power divided by weight gives the speed, so it gets faster as
  weight fades, from 90 to 250 km/h. Above the air it lives on sunlight, so it waits, petals folded, while the Earth hides
  the sun.
- **The pendulum.** Nothing on the way is weightless: at 400 km you still weigh 88% of what you do at sea, because
  the ribbon carries you. The pendulum in the cabin swings slower and wider as gravity fades, and drifts at the end.
- **The last night.** Around the equinox, the sun passes behind the Earth every midnight, seen from the station. All
  the sunrises and sunsets of the world then light up as one ring.

What is generous:

- The two lighthouses of the atolls are invented, and so are the islets on Huvadhu's rim.
- The solar petals are lighter than anything built so far.
- The radiation belts are not shown, though a real cabin would need heavy shielding for the first days.
- While the petals open, the small clouds below catch the sun some minutes early.
- The one shooting star of the first night takes a fifth of the time that it should. Time runs 160 times faster there.

## What to look for on your own

- **The port by day,** from the promenade; the hall under the tower, with its paper lamps.
- **Huvadhu and Fuvahmulah,** the atolls to the north and south of the anchor, from a few hundred metres up.
- **Satellites,** which cross the ribbon between 150 and 2,600 km in a blink: they are in orbit, and you are not.
- **23,750 km,** close to the lowest place from which what is let go misses the Earth. It swings by at the height of a low orbit. A
  cradle there sends off a ship.
- **The end of the ribbon,** 96,000 km up. Fly outwards from the station, with Shift. The counterweight is what is left of
  the climbers that built the ribbon, and here "up" is where things fall.

## Controls

The film plays by itself. Drag to look around and use the wheel to get closer; the camera returns when you let go.
The line on the right is the ribbon: click on it to go to a height.

| Key          |                                        |
| ------------ | -------------------------------------- |
| Space        | pause                                  |
| ← →          | scene before, scene after              |
| Enter        | leave the film, return to it           |
| W A S D, Q E | fly; Shift is faster, Alt slower       |
| 1 2 3 4      | cabin, beside, above, below            |
| M, H         | sound, hide everything but the picture |

Add a scene to the address to begin there, such as `#night` or `#eclipse`.

## How it is made

Raw WebGPU and TypeScript, without an engine. There are no satellite images: coastlines, reefs, mountain ranges and
cities come as 63 kB of numbers, and everything else about the Earth (relief, climate, weather, sea, air, lights) is computed
when the page starts. What is built was modelled and lit in Blender by scripts. All sound is synthesised.

```sh
pnpm install
pnpm models   # once, some 4 minutes: needs Blender 5 as `blender` on the PATH
pnpm dev      # http://localhost:5190
pnpm check    # types, lint, tests
pnpm build    # dist/index.html, the whole journey in one file
```

[AGENTS.md](AGENTS.md) explains the code and the tools.

## Sources

- Obayashi Corporation, [The Space Elevator Construction Concept](https://www.obayashi.co.jp/en/thinking/detail/space_elevator.html)
- International Space Elevator Consortium, [Tether-climber interface](https://www.isec.org/s/ISEC-Study-2023-Tether-Interface.pdf) (2023)
  and [Design considerations for climbers](https://space-elevator.squarespace.com/s/2013StudyReport_DesignConsiderationsClimbers.pdf) (2013)
- B. C. Edwards, [The Space Elevator](https://www.niac.usra.edu/files/studies/final_report/521Edwards.pdf), NIAC phase II
- S. Hillaire, A Scalable and Production Ready Sky and Atmosphere Rendering Technique (2020)
- Coastlines: [Natural Earth](https://www.naturalearthdata.com). Stars: [Yale Bright Star Catalogue](http://tdc-www.harvard.edu/catalogs/bsc5.html).
  Typeface: [Newsreader](https://github.com/productiontype/Newsreader), under the [SIL Open Font License](assets/newsreader-OFL.txt).
