# The premise

A guided, contemplative ride from the sea to geostationary orbit. Everything on the screen has to be plausible physics or
plausible engineering, and the point of it all is beauty. Show, don't tell.

- **Anchor**: latitude 0, longitude 73.5° E, in the Equatorial Channel of the Maldives, between Huvadhu and Fuvahmulah.
- **Date**: departure on 13 March 2076 at 05:33, local mean time. Near the equinox the sun is in the plane of the
  equator: it rises due east, passes along the ribbon at noon, and slips behind the Earth every midnight as seen from the
  station. On the last night the moon is full.
- **Ribbon**: 1 m wide and micrometres thick, of layered graphene, 96,000 km long. Its flat side faces east and west. The
  counterweight is what is left of the climbers that built it.
- **Climber**: grips the ribbon with opposed wheels, 250 km/h at most. Below 40 km, power comes along the ribbon; above,
  from eight solar petals, 60 m long. So it rests in the shadow of the Earth, and gets faster as weight fades. The first
  night is spent at 1,700 km, above the lights of India.
- **Arrival**: on the eighth day, some hours before the midnight at which all sunrises and sunsets become one ring.
- **Character of what is built**: a fine observatory, a night train, Japanese modernism. Pale ceramic, timber, brass,
  curved glass and low light, together with real hardware where hardware is needed. [src/things/DESIGN.md](src/things/DESIGN.md)
  has the dimensions.
- **A story in the margins**: a family looks up at the port. A child draws the climber, watches the night, and the drawing
  drifts over the real Earth in the end. No scene mentions it.

# Space, units and light

- **Site frame**: the origin is where the ribbon meets the sea. +y is up along the ribbon, +x east, +z south, in metres.
  The centre of the Earth is at (0, -R, 0) with R = 6378137, and the axis of the Earth points to -z.
- A place at latitude φ and longitude λ, with L = λ - 73.5°, has the unit vector from the centre
  (cos φ sin L, cos φ cos L, -sin φ).
- The CPU keeps doubles. Shaders get positions relative to the camera, in metres for things and in kilometres for the
  planet.
- Radiance is linear Rec.709. Sunlight above the air has an illuminance of 10, and all else is in true proportion or gently
  exaggerated. Every pass writes radiance times `frame.exposure`, so that nights fit into half floats.
- Depth is reversed, with an infinite far plane.
