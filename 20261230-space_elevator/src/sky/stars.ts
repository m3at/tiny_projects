import packed from '../../assets/stars.bin?url&inline';

/** Illuminance of a star of magnitude 0 as a share of the sun's. */
const MAGNITUDE_ZERO = 2e-11;

/** Stars fainter than those of the catalogue, whose places are made up, but not how many there are. */
const FAINT = { count: 26000, from: 6.3, to: 8.4 };

const star = (x: number, y: number, z: number, light: number, colour: number) => [
  x * light,
  y * light,
  z * light,
  colour,
];

/** A star at a random place, more likely near the plane of the Milky Way. */
function faintStar(random: () => number, sunlight: number) {
  const angle = random() * 2 * Math.PI;
  // A third is spread evenly, the others gather around the galactic equator.
  const height =
    random() < 0.36 ? random() * 2 - 1 : Math.tanh((random() + random() + random() - 1.5) * 0.42);
  const flat = Math.sqrt(1 - height * height);
  const [a, b] = [flat * Math.cos(angle), flat * Math.sin(angle)];
  // The transpose of the matrix in milky_way.wgsl.
  const x = -0.0548756 * a + 0.4941094 * b - 0.8676661 * height;
  const y = -0.8734371 * a - 0.4448296 * b - 0.1980764 * height;
  const z = -0.483835 * a + 0.7469822 * b + 0.4559838 * height;
  // There are three times as many for each magnitude.
  const magnitude =
    FAINT.to + Math.log(1 - random() * (1 - 3 ** (FAINT.from - FAINT.to))) / Math.log(3);
  return star(x, y, z, sunlight * MAGNITUDE_ZERO * 10 ** (-0.4 * magnitude), random() * 1.3 - 0.1);
}

/** The same numbers every time (mulberry32). */
function seeded(seed: number) {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}

/** Directions in equatorial coordinates times illuminance, and the colour index B-V, see tools/stars.py. */
export async function loadStars(sunlight: number) {
  const data = new DataView(await (await fetch(packed)).arrayBuffer());
  const known = data.byteLength / 6;
  const stars = new Float32Array((known + FAINT.count) * 4);
  for (let i = 0; i < known; i++) {
    const ascension = (data.getUint16(i * 6, true) / 65535) * 2 * Math.PI;
    const declination = (data.getUint16(i * 6 + 2, true) / 65535 - 0.5) * Math.PI;
    const magnitude = data.getUint8(i * 6 + 4) / 28 - 2;
    const light = sunlight * MAGNITUDE_ZERO * 10 ** (-0.4 * magnitude);
    const flat = Math.cos(declination);
    const colour = data.getUint8(i * 6 + 5) / 100 - 0.5;
    stars.set(
      star(
        flat * Math.cos(ascension),
        flat * Math.sin(ascension),
        Math.sin(declination),
        light,
        colour,
      ),
      i * 4,
    );
  }
  const random = seeded(7);
  for (let i = known; i < known + FAINT.count; i++) stars.set(faintStar(random, sunlight), i * 4);
  return stars;
}
