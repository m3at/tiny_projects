import type { Vec3 } from '../linear/vec3.ts';
import { lerp, ramp } from '../math.ts';
import {
  type AircraftMesh,
  addCrew,
  ellipsoid,
  Material,
  MeshBuilder,
  refine,
  type Surface,
  slab,
} from './aircraft-mesh.ts';

/** Rows of z, height of keel, chine and roof, half width, squareness; from the bow to the step. */
const FOREBODY = [
  [-7.85, -0.78, -0.74, -0.7, 0.03, 2],
  [-7.76, -1.08, -0.78, -0.42, 0.25, 2],
  [-7.55, -1.36, -0.87, -0.2, 0.48, 2.1],
  [-7.23, -1.65, -1.04, 0.02, 0.69, 2.6],
  [-6.73, -1.9, -1.32, 0.25, 0.92, 3.6],
  [-6.4, -2.02, -1.46, 0.39, 1.04, 4.6],
  [-5.95, -2.12, -1.57, 0.9, 1.14, 5],
  [-5.4, -2.18, -1.63, 1.01, 1.23, 5.5],
  [-4.53, -2.2, -1.66, 1.04, 1.3, 6.3],
  [-3.83, -2.2, -1.66, 1.04, 1.32, 9],
  [0.6, -2.2, -1.66, 1.04, 1.32, 9],
];
const AFTERBODY = [
  [0.6, -1.9, -1.38, 1.04, 1.32, 9],
  [1.42, -1.8, -1.33, 1.04, 1.29, 9],
  [2.6, -1.68, -1.26, 1.04, 1.08, 9],
  [8.3, -0.98, -0.77, 1.02, 0.47, 8],
  [11.6, -0.65, -0.56, 1, 0.2, 6],
];
/** The same for the floats under the wings. */
const FLOAT = [
  [-1.5, 0.05, 0.09, 0.13, 0.02, 2],
  [-1.36, -0.17, 0, 0.22, 0.2, 2.1],
  [-0.9, -0.46, -0.16, 0.21, 0.33, 2.3],
  [-0.1, -0.68, -0.37, 0.12, 0.39, 2.4],
  [0.7, -0.71, -0.5, -0.05, 0.36, 2.4],
  [1.4, -0.65, -0.55, -0.24, 0.24, 2.3],
  [1.68, -0.62, -0.58, -0.45, 0.1, 2],
];

/** The flight deck is hollow between these, above its floor. */
const DECK = { from: -6.4, to: -4.53, floor: 0.12 };

/** Outline of the glazing above the deck, at five heights: half of its corners from bow to stern. */
const GLAZING = [
  { y: -0.05, corners: [[0, -6.83], [0.9, -6.55], [1.17, -5.78], [1.29, -4.5]] }, // biome-ignore format: one row
  { y: 0.5, corners: [[0, -6.32], [0.817, -6.095], [1.07, -5.496], [1.25, -4.5]] }, // biome-ignore format: one row
  { y: 0.88, corners: [[0, -5.97], [0.76, -5.78], [1, -5.3], [1.13, -4.5]] }, // biome-ignore format: one row
  { y: 0.97, corners: [[0, -5.84], [0.64, -5.67], [0.87, -5.25], [1.01, -4.5]] }, // biome-ignore format: one row
  { y: 1.045, corners: [[0, -5.5], [0.3, -5.45], [0.45, -5.15], [0.66, -4.5]] }, // biome-ignore format: one row
];

const mirrored = (half: Vec3[]): Vec3[] => [
  ...half,
  ...half.slice(1, -1).toReversed().map(([x, y, z]): Vec3 => [-x, y, z]), // biome-ignore format: half a ring
];

/** Skins a boat: a boxy body, whose flat or flaring bottom meets it at sharp chines. */
function boat(rows: number[][], x = 0) {
  return rows.map(([z = 0, keel = 0, chine = 0, roof = 0, width = 0, power = 2]) => {
    // Heights and widths are shares; the sides get their own points for the light to vary along.
    const angles = [
      ...[0, 0.6, 0.66].map((across) => Math.PI / 2 - Math.asin(across ** (power / 2))),
      ...[0.75, 0.5, 0.25].map((t) =>
        lerp(Math.asin(0.66 ** (power / 2)), Math.acos(0.66 ** (power / 2)), t),
      ),
      ...[0.66, 0.44, 0.22, 0].map((up) => Math.asin(up ** (power / 2))),
    ];
    const above = angles.map(
      (a): Vec3 => [
        width * Math.cos(a) ** (2 / power),
        chine + (roof - chine) * Math.sin(a) ** (2 / power),
        z,
      ],
    );
    const flare = lerp(1.5, 1, ramp(-6.5, -3.5, z));
    const below = [0.66, 0.33, 0].map(
      (across): Vec3 => [width * across, keel + (chine - keel) * across ** flare, z],
    );
    const points = mirrored([...above, ...below]);
    return { points: points.map(([px, py, pz]): Vec3 => [x + px, py, pz]) };
  });
}

/** Rings around an axis from left to right, from rows of x and radius. */
const wheel = ([x, y, z]: Vec3, rows: number[][]) =>
  rows.map(([along = 0, r = 0]) => ({
    points: Array.from({ length: 20 }, (_, i): Vec3 => {
      const a = (i / 20) * 2 * Math.PI;
      return [x + along, y + Math.cos(a) * r, z + Math.sin(a) * r];
    }),
  }));

const WING: [lead: number, trail: number] = [-1.13, 2.42];
const wing = (side: number): Surface => ({
  root: [0, 1.38],
  axis: [side, 0],
  ribs: [0, 1.3, 3.5, 6, 9.2, 11.5, 13.72].map((x) => [x, ...WING, 0.72]),
  belly: 0.8,
});
const winglet = (side: number): Surface => ({
  root: [side * 13.68, 1.06],
  axis: [side * 0.326, 0.945],
  ribs: [
    [0, -1.14, 2.52, 0.2],
    [0.25, -1.02, 2.36, 0.16],
    [1.5, -0.62, 1.34, 0.09],
    [1.58, -0.5, 1.2, 0.05],
  ],
});
const strut = (side: number): Surface => ({
  root: [side * 13.07, 1.25],
  axis: [0, -1],
  ribs: [
    [0, -0.55, 0.92, 0.2],
    [1.3, -0.4, 0.72, 0.17],
  ],
});
const tailplane = (side: number): Surface => ({
  root: [0, 2.95],
  axis: [side, 0],
  ribs: [
    [0, 8.67, 11.37, 0.38],
    [2.5, 8.67, 11.37, 0.37],
    [5, 8.67, 11.37, 0.36],
    [5.25, 8.74, 11.3, 0.3],
    [5.44, 8.95, 11.1, 0.2],
    [5.53, 9.3, 10.8, 0.07],
  ],
});
const finlet = (side: number, up: number): Surface => ({
  root: [side * 2.13, 2.95],
  axis: [0, up],
  ribs: [
    [0, 8.25, 10.3, 0.22],
    [1.08, 9.42, 10.72, 0.16],
    [1.17, 9.62, 10.7, 0.08],
  ],
});
const FIN: Surface = {
  root: [0, 0.9],
  axis: [0, 1],
  ribs: [
    [0, 6.72, 11.53, 0.6],
    [2, 8.06, 11.7, 0.44],
    [4.85, 9.97, 11.92, 0.22],
    [5.12, 10.22, 11.95, 0.18],
    [5.28, 10.7, 11.9, 0.08],
  ],
};

/** An engine above the wing, from its spinner to its exhaust, and the air intake at its chin. */
function engine(mesh: MeshBuilder, x: number) {
  mesh.fairing(
    [0, 0.02, 0.08, 0.2, 0.4, 0.65, 1].map((t) => {
      const r = 0.29 * t ** 0.55 + 1e-3;
      return [-3.93 + 0.76 * t, x, 2.1, r, r];
    }),
    Material.Metal,
    { count: 28 },
  );
  mesh.fairing(
    refine(
      [
        [-3.17, x, 2.09, 0.3, 0.3, 2],
        [-3.13, x, 1.85, 0.33, 0.55, 2.5],
        [-3.07, x, 1.84, 0.36, 0.6, 2.8],
        [-2.7, x, 1.88, 0.395, 0.66, 3],
        [-2, x, 1.96, 0.415, 0.72, 3.2],
        [-1.1, x, 1.965, 0.42, 0.765, 3.4],
        [-0.1, x, 1.94, 0.42, 0.74, 3.4],
        [0.9, x, 1.85, 0.4, 0.65, 3.2],
        [1.6, x, 1.8, 0.35, 0.47, 2.8],
        [2.05, x, 1.81, 0.27, 0.29, 2.2],
      ],
      1,
    ),
    Material.Body,
    { count: 28 },
  );
  const exhaust = [
    [1.95, x, 1.83, 0.235, 0.235],
    [2.36, x, 1.85, 0.225, 0.215],
    [2.36, x, 1.85, 0.2, 0.19],
    [2.05, x, 1.84, 0.2, 0.19],
  ];
  mesh.fairing(exhaust, (segment) => (segment < 2 ? Material.Metal : Material.Interior), {
    count: 24,
  });
  const chin = [
    [-3.165, x, 1.52, 0.235, 0.115],
    [-3.25, x, 1.52, 0.255, 0.13],
    [-3.29, x, 1.52, 0.275, 0.148],
    [-3.26, x, 1.52, 0.3, 0.17],
    [-3.05, x, 1.53, 0.33, 0.21],
    [-2.6, x, 1.55, 0.33, 0.21],
  ];
  mesh.fairing(chin, (segment) => (segment < 1 ? Material.Interior : Material.Body), {
    count: 28,
    power: 3,
  });
  // A web splits the intake in two.
  mesh.box([x - 0.035, 1.38, -3.27], [x + 0.035, 1.66, -3.1], Material.Body);
  // What carries the engine reaches below the leading edge.
  mesh.fairing(
    refine(
      [
        [-1.95, x, 1.25, 0.2, 0.05],
        [-1.7, x, 1.17, 0.35, 0.26],
        [-1.2, x, 1.14, 0.38, 0.32],
        [-0.4, x, 1.16, 0.34, 0.27],
        [0.5, x, 1.25, 0.12, 0.1],
      ],
      1,
    ),
    Material.Body,
    { count: 24, power: 3 },
  );
}

/** Two doors of the water tanks on one side, which drop open around their outer edges. */
function tankDoors(mesh: MeshBuilder, side: number) {
  const bottom = (x: number) => -2.2 + (0.54 / 1.32) * x;
  const [inner, outer] = [0.1, 0.86];
  const door = mesh.hinge({
    pivot: [side * outer, bottom(outer), 0],
    axis: [0, 0, 1],
    angle: ({ doors }) => side * doors * 1.45,
  });
  for (const [from, to] of [
    [-2.35, -0.98],
    [-0.9, 0.42],
  ] as const) {
    // biome-ignore format: fore and aft
    const ring = (z: number) => ({
      points: [
        [inner, 0.01],
        [outer, 0.01],
        [outer, -0.025],
        [inner, -0.025],
      ].map(([x = 0, off = 0]): Vec3 => [side * x, bottom(x) + off, z]),
    });
    mesh.loft([ring(from), ring(to)], Material.Body, door);
  }
}

/** Builds a large twin-engined flying boat that drops water, nose towards -z. */
export function buildScooper(): AircraftMesh {
  const mesh = new MeshBuilder();
  mesh.tip = [14.2, 2.5];
  mesh.hulls.push({ centre: [0, -0.5], size: [1.24, 1.55], ends: [-7.85, -5.6, 1, 15] });

  const bow = refine(FOREBODY, 1);
  const [ahead, deck, behind] = [
    bow.filter(([z = 0]) => z <= DECK.from),
    bow.filter(([z = 0]) => z >= DECK.from && z <= DECK.to),
    bow.filter(([z = 0]) => z >= DECK.to),
  ].map((rows) => boat(rows)) as [ReturnType<typeof boat>, ReturnType<typeof boat>, ReturnType<typeof boat>]; // biome-ignore format: one list
  const open = deck.map(({ points }) => ({
    points: points.map(([x, y, z]): Vec3 => [x, Math.min(y, DECK.floor), z]),
  }));
  const bulkhead = ahead.length + open.length - 1;
  mesh.loft([...ahead, ...open, ...behind, ...boat(refine(AFTERBODY, 3))], (segment) =>
    segment === ahead.length - 1 || segment === bulkhead ? Material.Interior : Material.Body,
  );
  mesh.box([-0.85, 0.1, -6.1], [0.85, 0.34, -5.85], Material.Interior);
  for (const side of [-1, 1]) addCrew(mesh, [side * 0.46, 0.6, -5.2], true);
  mesh.loft(ellipsoid([0, -0.62, -7.86], [0.2, 0.21, 0.22], 20), Material.Body);

  // The wing sits on the roof, in a fairing as wide as the hull.
  mesh.fairing(
    refine(
      [
        [-1.8, 0, 0.9, 1.05, 0.13],
        [-1.4, 0, 0.98, 1.24, 0.3],
        [-0.9, 0, 1.12, 1.31, 0.5],
        [-0.3, 0, 1.2, 1.325, 0.57],
        [0.6, 0, 1.19, 1.325, 0.56],
        [1.6, 0, 1.08, 1.28, 0.45],
        [2.6, 0, 0.98, 1.08, 0.27],
        [3.2, 0, 0.85, 0.97, 0.24],
        [4.1, 0, 0.7, 0.75, 0.25],
      ],
      2,
    ),
    Material.Body,
    { count: 28, power: 6 },
  );

  // Aerials on the roof and the spine, and a pole above the windscreen.
  for (const [z = 0, y = 0, height = 0] of [
    [-4.5, 1, 0.42],
    [4.7, 1, 0.34],
    [-5.3, 1, 0.16],
  ]) {
    mesh.fairing(
      [
        [z, 0, y, 0.004, 0.02],
        [z + 0.2 * height, 0, y + 0.25 * height, 0.02, 0.27 * height],
        [z + 0.75 * height, 0, y + 0.5 * height, 0.022, 0.52 * height],
        [z + height, 0, y + 0.5 * height, 0.006, 0.52 * height],
      ],
      Material.Body,
    );
  }

  for (const side of [-1, 1]) {
    engine(mesh, side * 3.53);
    mesh.hulls.push({
      centre: [side * 3.53, 1.95],
      size: [0.41, 0.74],
      ends: [-3.3, -2.7, 1, 2.3],
    });

    // Rails along the chines throw the bow wave aside, and strakes on the bow hold down the spray.
    mesh.fairing(
      refine(FOREBODY.slice(2), 1).map(([z = 0, , chine = 0, , width = 0]) => [
        z,
        side * (width + 0.015),
        chine - 0.01,
        0.05 * ramp(-7.6, -6.5, z) + 0.01,
        0.035,
      ]),
      Material.Body,
    );
    mesh.fairing(
      [
        [-7.6, side * 0.42, -0.55, 0.02, 0.012],
        [-7.4, side * 0.6, -0.56, 0.09, 0.022],
        [-6.9, side * 0.87, -0.58, 0.09, 0.022],
        [-6.5, side * 1.02, -0.59, 0.02, 0.012],
      ],
      Material.Body,
    );

    // The main wheels fold up against the hull.
    const tyre = [
      [-0.2, 0.3],
      [-0.2, 0.44],
      [-0.12, 0.53],
      [0.06, 0.53],
      [0.13, 0.45],
      [0.13, 0.27],
      [0.07, 0.25],
      [0.08, 0.1],
      [0.13, 0.08],
    ].map(([along = 0, r = 0]) => [side * along, r]);
    mesh.loft(wheel([side * 1.3, 0.12, 1.12], tyre), (segment) =>
      segment < 5 ? Material.Interior : Material.Metal,
    );

    mesh.foil(wing(side), Material.Wing, 0.73, [9.2, 13.6], ({ roll }) => -side * roll * 0.35, {
      reach: [side * 13.7, 0, 0],
      chords: [3.5, 3.5],
    });
    mesh.loft(slab(winglet(side), [0, 1], [0, 1.58]), Material.Wing);
    mesh.loft(ellipsoid([side * 13.76, 1.3, -1.1], [0.05, 0.05, 0.12], 8), Material.Light);

    // Brackets of the flaps.
    for (const x of [2.08, 4.3, 6.1, 8.4]) {
      mesh.fairing(
        [
          [0.6, side * x, 1.2, 0.02, 0.06],
          [1.1, side * x, 1.02, 0.045, 0.28],
          [1.45, side * x, 0.93, 0.045, 0.38],
          [1.7, side * x, 1, 0.04, 0.33],
          [2.15, side * x, 1.31, 0.02, 0.05],
        ],
        Material.Body,
        { power: 5 },
      );
    }

    mesh.loft(boat(refine(FLOAT, 1), side * 13.07), Material.Body);
    mesh.loft(slab(strut(side), [0, 1], [0, 1.3]), Material.Fin);

    mesh.foil(tailplane(side), Material.Wing, 0.62, [0.4, 5], ({ pitch }) => -pitch * 0.4, {
      reach: [side * 5.4, 0, 0],
      chords: [2.7, 2.4],
    });
    for (const up of [-1, 1]) mesh.loft(slab(finlet(side, up), [0, 1], [0, 1.17]), Material.Fin);

    tankDoors(mesh, side);
  }

  // Scoops behind the step, which swing down into the water with their mouths ahead.
  const probe = mesh.hinge({
    pivot: [0, -1.68, 1.34],
    axis: [1, 0, 0],
    angle: ({ probes }) => -probes * 1.05,
  });
  for (const x of [-0.34, 0.34]) {
    const scoop = [
      [1.2, x, -1.76, 0.05, 0.03],
      [0.8, x, -1.8, 0.075, 0.055],
      [0.74, x, -1.8, 0.085, 0.065],
      [0.8, x, -1.8, 0.095, 0.075],
      [1.34, x, -1.7, 0.08, 0.06],
    ];
    mesh.fairing(scoop, (segment) => (segment < 1 ? Material.Interior : Material.Metal), {
      count: 16,
      power: 5,
      part: probe,
    });
  }

  mesh.foil(FIN, Material.Fin, 0.6, [0.3, 4.6], ({ yaw }) => yaw * 0.4, {
    reach: [0, 5.2, 3.6],
    chords: [4.8, 1.7],
  });
  mesh.fairing(
    refine(
      [
        [7.32, 0, 2.9, 0.015, 0.015],
        [7.42, 0, 2.9, 0.14, 0.14],
        [7.75, 0, 2.9, 0.26, 0.26],
        [8.4, 0, 2.92, 0.33, 0.33],
        [9.6, 0, 2.94, 0.3, 0.3],
        [10.9, 0, 2.95, 0.12, 0.15],
        [11.4, 0, 2.95, 0.03, 0.03],
      ],
      1,
    ),
    Material.Body,
    { count: 28 },
  );
  mesh.loft(ellipsoid([-0.001, 6.2, 11.2], [0.05, 0.08, 0.09], 8), Material.Light);

  mesh.blades = 4;
  for (const side of [-1, 1]) mesh.propeller([side * 3.53, 2.1, -3.3], 1.98);
  mesh.layer(Material.Glass, [0, 0.6, -5.6], () =>
    mesh.loft(
      GLAZING.map(({ y, corners }) => ({
        points: mirrored([
          ...corners.map(([x = 0, z = 0]): Vec3 => [x, y, z]),
          [0, y, DECK.to + 0.04],
        ]),
      })),
      Material.Glass,
    ),
  );
  return mesh.finish();
}
