import type { Vec3 } from '../linear/vec3.ts';
import {
  type AircraftMesh,
  addCrew,
  ellipsoid,
  hoop,
  interpolate,
  Material,
  MeshBuilder,
  onSurface,
  type Ring,
  refine,
  type Surface,
} from './aircraft-mesh.ts';

/**
 * Rows of z, then along half a cross-section from the keel up: height of the keel; the chine; where the side
 * bends; the belt, which the canopy stands on; and the height of the top.
 */
const HULL = [
  [-2.9, -0.61, 0.09, -0.59, 0.1, -0.55, 0.001, -0.54, -0.54],
  [-2.875, -0.66, 0.18, -0.605, 0.2, -0.527, 0.001, -0.508, -0.508],
  [-2.78, -0.745, 0.28, -0.63, 0.32, -0.478, 0.001, -0.45, -0.45],
  [-2.44, -0.89, 0.435, -0.695, 0.52, -0.36, 0.01, -0.315, -0.314],
  [-2.34, -0.915, 0.47, -0.71, 0.56, -0.345, 0.24, -0.292, -0.268],
  [-1.9, -0.975, 0.555, -0.757, 0.655, -0.365, 0.51, -0.27, -0.08],
  [-1.2, -1, 0.612, -0.787, 0.695, -0.355, 0.585, -0.28, 0.185],
  [-0.55, -1, 0.625, -0.797, 0.655, -0.37, 0.56, -0.2, 0.4],
  [-0.28, -1, 0.625, -0.8, 0.56, -0.41, 0.49, -0.03, 0.45],
  [-0.05, -1, 0.62, -0.8, 0.43, -0.48, 0.39, -0.05, 0.4],
  [0.25, -1, 0.605, -0.8, 0.25, -0.54, 0.23, -0.1, 0.4],
  [0.255, -0.905, 0.603, -0.8, 0.25, -0.54, 0.225, -0.1, 0.4],
  [0.6, -0.9, 0.52, -0.785, 0.045, -0.575, 0.03, -0.2, 0.4],
  [0.605, -0.9, 0.518, -0.785, 0.1, -0.575, 0.001, -0.545, -0.544],
  [1, -0.885, 0.39, -0.755, 0.24, -0.59, 0.001, -0.585, -0.585],
  [1.8, -0.845, 0.215, -0.655, 0.16, -0.46, 0.001, -0.435, -0.435],
  [2.235, -0.82, 0.165, -0.59, 0.12, -0.33, 0.001, -0.27, -0.27],
  [2.24, -0.655, 0.164, -0.59, 0.12, -0.33, 0.001, -0.27, -0.27],
  [2.6, -0.62, 0.125, -0.53, 0.08, -0.27, 0.001, -0.2, -0.2],
  [3.2, -0.53, 0.08, -0.465, 0.05, -0.33, 0.001, -0.3, -0.3],
  [3.76, -0.385, 0.02, -0.38, 0.012, -0.36, 0.001, -0.35, -0.35],
];
/** Where the canopy starts and ends, and the floor below it. */
const CABIN = { from: -2.44, to: -0.28, floor: -0.72 };

/** Points of half a cross-section from the keel to the chine, on to the belt, and on to the top. */
const [BOTTOM, SIDE, ROOF] = [4, 9, 9];

type Half = [x: number, y: number][];
const steps = (count: number) => Array.from({ length: count }, (_, i) => (i + 1) / count);

/** Half of the outer skin, up to the belt. */
function flank(row: number[]): Half {
  const [, keel = 0, chineX = 0, chineY = 0, bendX = 0, bendY = 0, beltX = 0, beltY = 0] = row;
  return [
    [0, keel],
    ...steps(BOTTOM).map((t): Half[number] => [chineX * t, keel + (chineY - keel) * t ** 0.9]),
    ...steps(SIDE).map((t): Half[number] => {
      // The weight of the bend makes it a soft shoulder rather than an egg.
      const [a, b, c] = [(1 - t) ** 2, 3.6 * t * (1 - t), t * t];
      const sum = a + b + c;
      return [
        (a * chineX + b * bendX + c * beltX) / sum,
        (a * chineY + b * bendY + c * beltY) / sum,
      ];
    }),
  ];
}

/** Half of what the canopy or the body encloses above the belt. */
function roof([z = 0, , , , , , beltX = 0, beltY = 0, top = 0]: number[]): Half {
  const round = 2 / (z < CABIN.to ? 2.3 : 3);
  return steps(ROOF).map((t) => {
    const a = (t * Math.PI) / 2;
    return [beltX * Math.cos(a) ** round, beltY + (top - beltY) * Math.sin(a) ** round];
  });
}

/** Half of the cabin instead: a narrow sill, a wall and the floor. */
function tub([z = 0, , , , , , beltX = 0, beltY = 0]: number[]): Half {
  const floor = z < -1.98 ? beltY - 0.02 : CABIN.floor;
  const [sill, foot] = [Math.max(beltX - 0.035, 0), Math.max(beltX - 0.07, 0)];
  return [
    [sill, beltY - 0.004],
    [foot, floor],
    ...steps(ROOF - 2).map((t): Half[number] => [foot * (1 - t), floor]),
  ];
}

const whole = (z: number, half: Half): Ring => ({
  points: [
    ...half.map(([x, y]): Vec3 => [x, y, z]),
    ...half
      .slice(1, -1)
      .reverse()
      .map(([x, y]): Vec3 => [-x, y, z]),
  ],
});

/** Rows of z, x of the outer edge, height, thickness above and below: the starboard sponson. */
const SEAWING = [
  [-1.8, 0.55, -0.595, 0.012, 0.012],
  [-1.66, 0.66, -0.6, 0.05, 0.045],
  [-1, 0.96, -0.625, 0.088, 0.075],
  [-0.5, 1.09, -0.645, 0.09, 0.085],
  [0.25, 1.19, -0.685, 0.13, 0.08],
  [0.55, 1.19, -0.71, 0.1, 0.065],
  [0.85, 1.14, -0.735, 0.05, 0.045],
  [1, 1.05, -0.75, 0.03, 0.03],
  [1.07, 0.92, -0.76, 0.006, 0.006],
];

/** Rows of z, height, half width, height above and depth below, squareness of the engine's cowling. */
const COWLING = [
  [-0.1, 0.34, 0.26, 0.2, 0.05, 2.6],
  [-0.45, 0.32, 0.32, 0.31, 0.05, 2.7],
  [-0.58, 0.31, 0.345, 0.335, 0.05, 2.7],
  [-0.6, 0.31, 0.36, 0.35, 0.06, 2.7],
  [-0.57, 0.31, 0.375, 0.365, 0.07, 2.7],
  [-0.2, 0.335, 0.385, 0.375, 0.12, 2.7],
  [0.1, 0.36, 0.385, 0.365, 0.25, 2.6],
  [0.4, 0.385, 0.345, 0.32, 0.28, 2.3],
  [0.62, 0.4, 0.285, 0.27, 0.26, 2.1],
  [0.72, 0.4, 0.245, 0.235, 0.23, 2],
  [0.725, 0.4, 0.225, 0.215, 0.21, 2],
  [0.6, 0.4, 0.2, 0.19, 0.19, 2],
];

/** Rows are [distance from the root, z of the leading edge, of the trailing edge, thickness]. */
const wing = (side: number): Surface => ({
  root: [side * 0.2, 0.3],
  axis: [side * 0.9994, 0.0349],
  ribs: refine(
    [
      [0, -0.8, 0.62, 0.27],
      [0.2, -0.76, 0.62, 0.23],
      [0.45, -0.72, 0.6, 0.2],
      [2.9, -0.7, 0.59, 0.195],
      // The leading edge droops from here on, which keeps the ailerons working in a stall.
      [2.92, -0.755, 0.59, 0.2],
      [3.1, -0.75, 0.55, 0.19],
      [4.5, -0.69, 0.12, 0.125],
      [4.75, -0.63, 0.07, 0.105],
      [4.92, -0.5, 0.1, 0.08],
      [5.02, -0.34, 0.17, 0.055],
      [5.08, -0.12, 0.25, 0.03],
      [5.1, 0.12, 0.31, 0.012],
    ],
    2,
  ),
  belly: 0.55,
});

const tailplane = (side: number): Surface => ({
  root: [0, 0.86],
  axis: [side, 0],
  ribs: refine(
    [
      [0, 3.08, 3.95, 0.1],
      [1.3, 3.42, 4, 0.055],
      [1.5, 3.52, 4.02, 0.045],
      [1.64, 3.68, 4.05, 0.03],
      [1.72, 3.86, 4.08, 0.018],
      [1.75, 4, 4.1, 0.008],
    ],
    2,
  ),
});

const FIN: Surface = {
  root: [0, -0.42],
  axis: [0, 1],
  ribs: [
    [0, 2.2, 3.72, 0.1],
    [0.18, 2.4, 3.74, 0.12],
    [0.3, 2.49, 3.79, 0.12],
    [0.6, 2.7, 3.9, 0.11],
    [1.18, 3.1, 3.92, 0.085],
    [1.3, 3.2, 3.92, 0.08],
  ],
};

/** Builds a small amphibian with a pusher propeller, nose towards -z. */
export function buildSeaplane(): AircraftMesh {
  const mesh = new MeshBuilder();
  mesh.tip = [5.28, 0.46];
  mesh.hulls.push({ centre: [0, -0.68], size: [0.6, 0.3], ends: [-2.9, -2, 0.4, 3.7] });
  mesh.hulls.push({ centre: [0, 0.4], size: [0.36, 0.3], ends: [-0.5, -0.3, 0.6, 1.1] });

  const rows = refine(HULL, 2);
  const inCabin = ([z = 0]: number[]) => z >= CABIN.from && z <= CABIN.to;
  const start = rows.findIndex(inCabin);
  const cabin = rows.filter(inCabin);
  const end = start + cabin.length;
  // The skin steps down into the cabin and up again, so the rows at both ends count twice.
  const skin = [...rows.slice(0, start + 1), ...cabin, ...rows.slice(end - 1)];
  const belt = BOTTOM + SIDE;
  const count = 2 * (belt + ROOF);
  mesh.loft(
    skin.map((row, i) => {
      const open = i > start && i <= end;
      return whole(row[0] ?? 0, [...flank(row), ...(open ? tub(row) : roof(row))]);
    }),
    (segment, column) =>
      segment >= start && segment <= end && column >= belt && column < count - belt
        ? Material.Interior
        : Material.Body,
  );

  mesh.loft(
    COWLING.map(([z = 0, y = 0, width = 0, top = 0, bottom = 0, power = 2], i) =>
      hoop({ z, y, width, top, bottom, power, rake: i < 5 ? -0.32 : 0 }, 36),
    ),
    (segment) => (segment < 3 || segment > 9 ? Material.Interior : Material.Body),
  );
  // The dashboard and its hood.
  mesh.fairing(
    [
      [-2.02, 0, -0.42, 0.42, 0.13],
      [-1.8, 0, -0.42, 0.47, 0.19],
      [-1.62, 0, -0.42, 0.49, 0.2],
      [-1.55, 0, -0.42, 0.46, 0.17],
    ],
    Material.Interior,
    { count: 24, power: 3 },
  );
  mesh.fairing(
    [0, 0.05, 0.3, 0.6, 0.85, 0.97, 1].map((t) => {
      const r = 0.155 * Math.sqrt(1 - t ** 1.7) + 1e-3;
      return [0.76 + 0.4 * t, 0, 0.4, r, r];
    }),
    Material.Metal,
    { count: 24 },
  );

  for (const side of [-1, 1]) {
    addCrew(mesh, [side * 0.27, 0.06, -0.95]);
    mesh.loft(
      refine(SEAWING, 1).map(([z = 0, edge = 0, y = 0, top = 0, bottom = 0]) =>
        hoop(
          {
            z,
            x: side * (0.2 + edge / 2),
            y,
            width: edge / 2 - 0.2,
            top,
            bottom,
            power: 2.6,
            belly: 3.5,
          },
          24,
        ),
      ),
      Material.Body,
    );
    mesh.casters.push({
      root: [side * 0.6, -0.66, -1.4],
      span: [side * 0.58, 0, 1],
      rootChord: 2.4,
      tipChord: 1.3,
    });

    const main = wing(side);
    mesh.foil(main, Material.Wing, 0.76, [2.75, 4.7], ({ roll }) => -side * roll * 0.35, {
      reach: [side * 5, 0.17, 0.15],
      chords: [1.5, 0.8],
    });
    mesh.foil(tailplane(side), Material.Wing, 0.66, [0.05, 1.45], ({ pitch }) => -pitch * 0.4, {
      reach: [side * 1.7, 0, 0.6],
      chords: [0.87, 0.4],
    });

    const [x, y] = onSurface(main, 0, 5.03);
    mesh.loft(ellipsoid([x, y, -0.31], [0.022, 0.018, 0.055], 14), Material.Light);
    // A strip of light that follows the skin of the nose.
    const strip = [-2.7, -2.68, -2.6, -2.5, -2.4, -2.3, -2.2, -2.18].map((z, i) => {
      const [across = 0, up = 0] = flank(interpolate(HULL, z))[BOTTOM + 5] ?? [];
      const r = i % 7 ? 0.01 : 0.002;
      return [z, side * across, up, r, r];
    });
    mesh.fairing(strip, Material.Light);
    // A strake along the foot of the fin.
    mesh.fairing(
      [
        [2.35, side * 0.06, -0.47, 0.06, 0.01],
        [2.9, side * 0.13, -0.44, 0.1, 0.014],
        [3.4, side * 0.16, -0.4, 0.12, 0.014],
        [3.8, side * 0.16, -0.37, 0.1, 0.004],
      ],
      Material.Body,
    );
  }
  mesh.loft(ellipsoid([0, 0.84, 3.95], [0.02, 0.02, 0.04], 8), Material.Light);
  // Aerials on the cowling and on the tail.
  for (const [z, y] of [
    [0.05, 0.72],
    [3.4, 0.9],
  ] as const) {
    // biome-ignore format: two of a kind
    mesh.fairing(
      [
        [z, 0, y, 0.004, 0.02],
        [z + 0.07, 0, y + 0.02, 0.008, 0.07],
        [z + 0.1, 0, y + 0.03, 0.003, 0.08],
      ],
      Material.Interior,
    );
  }

  mesh.foil(FIN, Material.Fin, 0.7, [0.1, 1.17], ({ yaw }) => yaw * 0.45, {
    reach: [0, 1.28, 0.98],
    chords: [1.5, 0.75],
  });
  mesh.casters.push({ root: [0, -0.6, -0.3], span: [0, 0.8, 0], rootChord: 0.9, tipChord: 0.9 });

  const steering = mesh.hinge({
    pivot: [0, -0.7, 2.27],
    axis: [0, 1, 0],
    angle: ({ yaw }) => yaw * 0.5,
  });
  mesh.fairing(
    [
      [2.25, 0, -0.735, 0.03, 0.085],
      [2.3, 0, -0.735, 0.045, 0.085],
      [2.55, 0, -0.71, 0.025, 0.075],
      [2.68, 0, -0.68, 0.004, 0.045],
    ],
    Material.Interior,
    { count: 16, power: 5, part: steering },
  );

  mesh.propeller([0, 0.4, 0.85], 0.87);
  mesh.layer(Material.Glass, [0, 0, -1.4], () =>
    mesh.loft(
      cabin.map((row) => {
        const [z = 0, , , , , , beltX = 0, beltY = 0] = row;
        const half: Half = [[beltX, beltY], ...roof(row)];
        const across = half.slice(0, -1).reverse();
        return {
          points: [
            ...half.map(([x, y]): Vec3 => [x, y, z]),
            ...across.map(([x, y]): Vec3 => [-x, y, z]),
          ],
        };
      }),
      Material.Glass,
    ),
  );
  return mesh.finish();
}
