import { type Geography, type Position, toMap } from './geography.ts';

/** How brightly people light their towns, by place (km on the plane of the maps), and how much of it is cool light. */
const CUSTOMS: [x: number, y: number, radius: number, light: number, cool: number][] = [
  [-2300, 2950, 700, 2.6, 0.45], // The Gulf
  [-2900, 2700, 700, 1.7, 0.35],
  [-2100, 3700, 900, 1.4, 0.4], // Iran
  [-4300, 3500, 700, 1.7, 0.2], // Egypt
  [400, 2200, 1700, 1, 0.3], // India
  [4300, 3300, 1600, 1.35, 0.5], // China
  [5200, 4450, 420, 0.12, 0.3], // North Korea
  [5450, 4150, 420, 2.2, 0.6], // South Korea
  [6200, 4500, 900, 2, 0.65], // Japan
  [-4600, -700, 2700, 0.35, 0.3], // Africa
  [-5800, 1200, 1500, 0.4, 0.3],
  [3700, 0, 1500, 0.9, 0.4], // Indonesia
];

/** Where they fish by night: longitude and latitude, how far they spread in kilometres, and how many boats. */
const FLEETS: [longitude: number, latitude: number, spread: number, count: number][] = [
  [100.6, 9.6, 130, 150], // Gulf of Thailand
  [102.5, 7.6, 120, 90],
  [97.6, 9.2, 90, 50], // Andaman Sea
  [70.6, 19.4, 130, 90], // Off Gujarat and Mumbai
  [72.6, 14.8, 90, 50],
  [75.2, 9.8, 60, 45], // Kerala
  [79.7, 9.4, 45, 35], // Palk Strait
  [81.9, 15.2, 80, 40],
  [107.6, 17.6, 110, 90], // Gulf of Tonkin
  [109.5, 11, 90, 60],
  [122.8, 29.5, 150, 110], // East China Sea
  [131.5, 37.5, 160, 90], // Sea of Japan
  [59.5, 20, 90, 25],
];

function customs([x, y]: Position) {
  let [light, cool, weight] = [1.2 * 0.05, 0.4 * 0.05, 0.05];
  for (const [u, v, radius, l, c] of CUSTOMS) {
    const w = Math.exp(-(((x - u) ** 2 + (y - v) ** 2) / radius ** 2) * 1.5);
    light += l * w;
    cool += c * w;
    weight += w;
  }
  return { light: light / weight, cool: cool / weight };
}

/** Pairs of vec4f for the lamps in ground_bake.wgsl: towns, and the roads that connect them. */
export function lampLists({ cities }: Geography) {
  const random = (seed: number) => {
    const s = Math.sin(seed * 127.1 + 311.7) * 43758.5453;
    return s - Math.floor(s);
  };
  const towns: number[] = [];
  const roads: number[] = [];
  cities.forEach(({ at, people }, i) => {
    const { light, cool } = customs(at);
    const own = random(i);
    const radius = 1.25 * (people / 1e5) ** 0.42;
    const hue = Math.max(0, Math.min(1, cool + (own - 0.5) * 0.7));
    towns.push(
      ...at,
      radius,
      0,
      34 * (people / 1e6) ** 0.22 * light * (0.6 + 0.8 * own),
      hue,
      0,
      0,
    );

    // To the nearest few that are not much smaller.
    const near = cities
      .map((other, j) => ({ j, other, away: Math.hypot(other.at[0] - at[0], other.at[1] - at[1]) }))
      .filter(({ j, other, away }) => j !== i && away < 420 && other.people > people * 0.5)
      .sort((a, b) => a.away - b.away)
      .slice(0, people > 1e6 ? 4 : 2);
    for (const { j, other, away } of near) {
      if (other.people === people && j < i) continue;
      const pieces = Math.max(2, Math.ceil(away / 14));
      const [dx, dy] = [other.at[0] - at[0], other.at[1] - at[1]];
      const bend = (k: number): Position => {
        const t = k / pieces;
        const wave =
          0.09 * Math.sin(Math.PI * t) * (random(i + j * 7) - 0.5) * 2 +
          0.02 * Math.sin(3 * Math.PI * t) * (random(i * 3 + j) - 0.5) * 2 +
          0.012 * Math.sin(7 * Math.PI * t) * (random(i * 5 + j) - 0.5) * 2;
        return [at[0] + dx * t - dy * wave, at[1] + dy * t + dx * wave];
      };
      const strength =
        (5.5 * light * Math.min(1, (Math.min(people, other.people) / 3e5) ** 0.35) * 60) /
        (60 + away);
      for (let k = 0; k < pieces; k++) roads.push(...bend(k), ...bend(k + 1), strength, 0.15, 0, 0);
    }
  });
  // Boats that lure squid and fish with green lamps, in loose fleets on the shelves.
  for (const [longitude, latitude, spread, count] of FLEETS) {
    const [x, y] = toMap(longitude, latitude);
    for (let i = 0; i < count; i++) {
      const [a, b, c, d] = [1, 2, 3, 4].map((k) =>
        random(longitude * 31 + latitude * 17 + i * 7.3 + k),
      ) as [number, number, number, number];
      const r = spread * Math.sqrt(-2 * Math.log(a + 1e-6)) * 0.6;
      towns.push(
        x + r * Math.cos(6.283 * b),
        y + 0.7 * r * Math.sin(6.283 * b),
        0.45 + 0.35 * c,
        0,
        26 + 60 * d * d,
        2,
        0,
        0,
      );
    }
  }
  return { towns: new Float32Array(towns), roads: new Float32Array(roads) };
}
