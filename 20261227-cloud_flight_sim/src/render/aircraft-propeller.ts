import {
  type AircraftMesh,
  addPilot,
  ellipsoid,
  GAP,
  hingeLine,
  hoop,
  Material,
  MeshBuilder,
  onSurface,
  refine,
  type Surface,
  slab,
} from './aircraft-mesh.ts';

/** Rows of z, height of the centre, half width, half height, squareness; aft of the cowling's lip. */
const FUSELAGE = [
  [-3.6, 0, 0.39, 0.39, 2.1],
  [-3.55, 0, 0.42, 0.425, 2.1],
  [-3.4, -0.01, 0.465, 0.475, 2.15],
  [-3, -0.02, 0.525, 0.56, 2.25],
  [-2.56, -0.02, 0.56, 0.62, 2.45],
  [-2.545, -0.02, 0.535, 0.597, 2.45],
  [-1.4, 0, 0.58, 0.66, 2.6],
  [-0.4, 0.02, 0.58, 0.67, 2.6],
  [0.6, 0.04, 0.54, 0.64, 2.5],
  [1.8, 0.1, 0.42, 0.5, 2.3],
  [3, 0.17, 0.27, 0.33, 2.2],
  [4.1, 0.22, 0.13, 0.2, 2.2],
  [4.7, 0.25, 0.03, 0.08, 2.2],
];

/** The same for the way out of the dark inside of the cowling, around its lip. */
const INLET = [
  [-3.2, 0, 0.25, 0.25, 2],
  [-3.5, 0, 0.335, 0.335, 2],
  [-3.6, 0, 0.35, 0.35, 2],
  [-3.625, 0, 0.37, 0.37, 2],
];

const CANOPY = [
  [-1.55, 0.56, 0.02, 0.02],
  [-1.3, 0.62, 0.26, 0.16],
  [-0.95, 0.68, 0.38, 0.33],
  [-0.4, 0.7, 0.43, 0.47],
  [0.2, 0.68, 0.41, 0.45],
  [0.85, 0.62, 0.32, 0.33],
  [1.5, 0.55, 0.18, 0.17],
  [1.95, 0.5, 0.02, 0.02],
];

const STATIONS = [0, 0.035, 0.06, 0.09, 0.13, 0.2, 0.35, 0.55, 0.72, 0.84, 0.92, 0.97, 0.992, 1];

/**
 * Ribs whose quarter chords lie on a straight, slightly swept line starting at z. The first ones swell
 * by `fillet` metres where they leave the fuselage.
 */
function ribs(
  shape: Record<'z' | 'span' | 'chord' | 'thickness' | 'sweep' | 'fillet', number>,
  planform: (s: number) => number,
) {
  return STATIONS.map((s) => {
    const chord = shape.chord * planform(s);
    const lead = shape.z + s * shape.sweep - 0.3 * chord;
    const swell = shape.fillet * Math.max(1 - s / 0.13, 0) ** 2;
    const thickness = shape.thickness * chord * (1 - 0.35 * s) + 2 * swell;
    return [s * shape.span, lead - 0.4 * swell, lead + chord + 2.4 * swell, thickness];
  });
}
const ellipse = (s: number) => Math.max(Math.sqrt(1 - (s * 0.9995) ** 2), 0.03);

const wing = (side: number): Surface => ({
  root: [side * 0.35, -0.38],
  axis: [side * 0.9955, 0.0946],
  ribs: ribs(
    { z: -0.7, span: 5.1, chord: 2.05, thickness: 0.15, sweep: 0.12, fillet: 0.16 },
    ellipse,
  ),
  belly: 0.7,
});

const tailplane = (side: number): Surface => ({
  root: [side * 0.05, 0.3],
  axis: [side * 0.9996, 0.03],
  ribs: ribs({ z: 4, span: 1.78, chord: 1, thickness: 0.1, sweep: 0.2, fillet: 0.05 }, ellipse),
});

const FIN: Surface = {
  root: [0, 0.25],
  axis: [0, 1],
  ribs: ribs(
    { z: 4.1, span: 1.45, chord: 1.25, thickness: 0.1, sweep: 0.45, fillet: 0 },
    (s) => (1 - 0.45 * s) * Math.sqrt(1 - 0.97 * s ** 7),
  ),
};

/** Builds a small propeller-driven sport aircraft, nose towards -z. */
export function buildPropeller(): AircraftMesh {
  const mesh = new MeshBuilder();
  mesh.hull({ centre: [0, 0], size: [0.56, 0.64], ends: [-3.6, -3, 0.4, 4.9] });

  mesh.loft(
    [...INLET, ...refine(FUSELAGE, 1)].map(([z = 0, y = 0, width = 0, top = 0, power = 2]) =>
      hoop({ z, y, width, top, power }, 40),
    ),
    (segment) => (segment < 2 ? Material.Interior : Material.Body),
  );
  // Spinner, oil cooler under the cowling, and the fin's long root.
  mesh.fairing(
    [0, 0.02, 0.08, 0.2, 0.4, 0.65, 1].map((t) => {
      const r = 0.29 * t ** 0.55 + 1e-3;
      return [-4.12 + 0.6 * t, 0, 0, r, r];
    }),
    Material.Metal,
    { count: 28 },
  );
  mesh.fairing(
    [
      [-2.7, 0, -0.6, 0.1, 0.05],
      [-3, 0, -0.58, 0.15, 0.085],
      [-3.03, 0, -0.58, 0.165, 0.1],
      [-2.9, 0, -0.585, 0.19, 0.125],
      [-2.4, 0, -0.6, 0.19, 0.12],
      [-1.8, 0, -0.6, 0.14, 0.09],
      [-1.2, 0, -0.58, 0.05, 0.04],
    ],
    (segment) => (segment < 1 ? Material.Interior : Material.Body),
    { count: 16, power: 2.6 },
  );
  mesh.fairing(
    refine(
      [
        [1.5, 0, 0.4, 0.02, 0.02],
        [2.4, 0, 0.36, 0.04, 0.13],
        [3.2, 0, 0.34, 0.055, 0.25],
        [3.9, 0, 0.34, 0.05, 0.42],
        [4.3, 0, 0.34, 0.02, 0.4],
      ],
      2,
    ),
    Material.Body,
  );
  // Aerial on the spine.
  mesh.fairing(
    [
      [1.75, 0, 0.55, 0.003, 0.02],
      [1.87, 0, 0.55, 0.01, 0.19],
      [1.92, 0, 0.55, 0.01, 0.2],
      [1.96, 0, 0.55, 0.003, 0.19],
    ],
    Material.Interior,
  );
  addPilot(mesh, [0, 0.86, -0.3], 0.05);

  for (const side of [-1, 1]) {
    const main = wing(side);
    const [inner, outer, hinge] = [2.9, 4.75, 0.76];
    const behind = hinge + GAP / 3;
    const aileron = mesh.hinge({
      ...hingeLine(main, hinge, [inner, outer]),
      angle: ({ roll }) => -side * roll * 0.35,
    });
    mesh.loft(slab(main, [0, 1], [0, inner]), Material.Wing);
    mesh.loft(slab(main, [0, hinge], [inner, outer]), Material.Wing);
    mesh.loft(slab(main, [behind, 1], [inner + GAP, outer - GAP]), Material.Wing, aileron);
    mesh.loft(slab(main, [0, 1], [outer, 5.1]), Material.Wing);
    mesh.caster({
      root: onSurface(main, 0, 0),
      span: [side * 4.9, 0.47, 0.35],
      rootChord: 2.05,
      tipChord: 1.1,
    });

    const tail = tailplane(side);
    const elevator = mesh.hinge({
      ...hingeLine(tail, 0.58, [0.1, 1.5]),
      angle: ({ pitch }) => -pitch * 0.4,
    });
    mesh.loft(slab(tail, [0, 0.58], [0, 1.78]), Material.Wing);
    mesh.loft(slab(tail, [0.58 + GAP / 3, 1], [0.1, 1.78]), Material.Wing, elevator);
    mesh.caster({
      root: onSurface(tail, 0, 0),
      span: [side * 1.7, 0.05, 0.35],
      rootChord: 1,
      tipChord: 0.5,
    });

    const [x, y] = onSurface(main, 0, 5.09);
    mesh.loft(ellipsoid([x, y, -0.62], [0.04, 0.04, 0.09], 8), Material.Light);

    for (const z of [-2.86, -2.66, -2.46]) {
      const pipe = [
        [z, side * 0.46, -0.27, 0.045, 0.045],
        [z + 0.1, side * 0.55, -0.28, 0.045, 0.05],
        [z + 0.24, side * 0.605, -0.29, 0.036, 0.055],
        [z + 0.24, side * 0.605, -0.29, 0.028, 0.046],
        [z + 0.12, side * 0.56, -0.28, 0.025, 0.04],
      ];
      mesh.fairing(pipe, (segment) => (segment < 2 ? Material.Metal : Material.Interior));
    }
  }
  const [x, y, z] = onSurface(wing(-1), 0, 3.6);
  mesh.fairing(
    [
      [z - 0.35, x, y - 0.1, 0.008, 0.008],
      [z + 0.1, x, y - 0.1, 0.012, 0.012],
      [z + 0.18, x, y - 0.05, 0.01, 0.06],
      [z + 0.3, x, y - 0.05, 0.004, 0.06],
    ],
    Material.Metal,
  );

  const [low, hinge] = [0.2, 0.6];
  const rudder = mesh.hinge({
    ...hingeLine(FIN, hinge, [low, 1.3]),
    angle: ({ yaw }) => yaw * 0.45,
  });
  mesh.loft(slab(FIN, [0, 1], [0, low]), Material.Fin);
  mesh.loft(slab(FIN, [0, hinge], [low, 1.45]), Material.Fin);
  mesh.loft(slab(FIN, [hinge + GAP / 3, 1], [low + GAP, 1.45]), Material.Fin, rudder);
  mesh.caster({ root: onSurface(FIN, 0, 0), span: [0, 1.4, 0.7], rootChord: 1.25, tipChord: 0.4 });

  mesh.layer(Material.Propeller, [0, 0, -3.85], () =>
    mesh.disc([0, 0, -3.85], 1.12, Material.Propeller),
  );
  mesh.layer(Material.Glass, [0, 0.9, 0], () =>
    mesh.loft(
      refine(CANOPY, 2).map(([z = 0, y = 0, width = 0, top = 0]) =>
        hoop({ z, y, width, top, power: 2.1 }, 32),
      ),
      Material.Glass,
    ),
  );
  return mesh.finish();
}
