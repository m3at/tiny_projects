import type { Vec3 } from '../linear/vec3.ts';
import {
  type AircraftMesh,
  addPilot,
  type Box,
  GAP,
  hingeLine,
  hoop,
  interpolate,
  Material,
  MeshBuilder,
  onSurface,
  refine,
  type Surface,
  slab,
} from './aircraft-mesh.ts';

/** Exit of the starboard nozzle; the port one mirrors it. */
export const NOZZLE = { centre: [0.8, 0, 6.85] as Vec3, radius: 0.46 };
const FLAME: Box = { low: [-1.4, -0.6, 6.86], high: [1.4, 0.6, 15.86] };
/** Bounds of both flames at a given reheat. */
export const flameBounds = (reheat: number): Box => ({
  low: FLAME.low,
  high: [FLAME.high[0], FLAME.high[1], FLAME.low[2] + 2.5 + 6.5 * reheat],
});
/** Bounds of the vapour above the wings, and of the cone that surrounds the jet near Mach 1. */
export const VAPOUR: Box = { low: [-4.6, 0.06, -3], high: [4.6, 0.95, 4.6] };
export const CONE: Box = { low: [-6, -6, -3], high: [6, 6, 4.6] };

/** Hinge line of ailerons and rudders as a chord fraction. */
const HINGE = 0.76;

/** Rows of z, half width, height of the chine, height above and depth below it, sharpness. */
const FUSELAGE = [
  [-8.5, 0.012, -0.24, 0.012, 0.012, 2, 2],
  [-8.2, 0.11, -0.235, 0.09, 0.085, 2, 2],
  [-7.5, 0.29, -0.21, 0.24, 0.21, 1.9, 2],
  [-6.6, 0.46, -0.17, 0.37, 0.33, 1.8, 2],
  [-5.6, 0.61, -0.12, 0.49, 0.44, 1.7, 2.1],
  [-4.4, 0.75, -0.05, 0.6, 0.54, 1.6, 2.2],
  [-3.2, 0.88, 0, 0.68, 0.6, 1.6, 2.4],
  [-1.8, 1.02, 0.04, 0.67, 0.6, 1.6, 2.6],
  [0, 1.12, 0.07, 0.58, 0.5, 1.6, 2.6],
  [2, 1.1, 0.07, 0.46, 0.4, 1.7, 2.6],
  [4, 0.9, 0.06, 0.36, 0.3, 1.8, 2.4],
  [4.6, 0.33, 0.05, 0.3, 0.26, 2, 2.2],
  [5.6, 0.28, 0.04, 0.21, 0.19, 2, 2.2],
  [6.6, 0.16, 0.03, 0.09, 0.09, 2, 2],
  [6.95, 0.1, 0.03, 0.03, 0.03, 2, 2],
];

/** Rows of z, x, y, half width, half height, squareness, rake of the starboard engine bay. */
const NACELLE = [
  [-2.7, 1.38, -0.4, 0.4, 0.41, 6, 0.42],
  [-1.6, 1.37, -0.41, 0.46, 0.46, 5, 0.3],
  [0.4, 1.18, -0.32, 0.58, 0.56, 3.4, 0],
  [2.5, 0.97, -0.16, 0.66, 0.65, 2.5, 0],
  [4.4, 0.84, -0.04, 0.67, 0.67, 2.1, 0],
  [5.5, 0.8, 0, 0.62, 0.62, 2, 0],
];

const CANOPY = [
  [-6.35, 0.2, 0.03, 0.02],
  [-6.0, 0.24, 0.2, 0.17],
  [-5.4, 0.3, 0.34, 0.44],
  [-4.7, 0.36, 0.42, 0.65],
  [-4.0, 0.4, 0.43, 0.66],
  [-3.2, 0.42, 0.38, 0.52],
  [-2.4, 0.42, 0.28, 0.35],
  [-1.7, 0.42, 0.16, 0.2],
];

/** A leading-edge extension that curves into a cropped delta. */
const WING_RIBS = [
  [0.5, -5.7, 3.9, 0.06],
  [0.68, -5.15, 3.9, 0.08],
  [0.85, -4.55, 3.9, 0.1],
  [1.05, -3.85, 3.9, 0.13],
  [1.3, -3.05, 3.9, 0.17],
  [1.55, -2.35, 3.9, 0.2],
  [1.8, -1.75, 3.88, 0.22],
  [2.1, -1.2, 3.82, 0.23],
  [2.5, -0.68, 3.74, 0.21],
  [3.5, 0.52, 3.5, 0.14],
  [4.6, 1.84, 3.24, 0.08],
  [5.2, 2.56, 3.1, 0.05],
];

const wing = (side: number): Surface => ({
  root: [0, 0.07],
  axis: [side * Math.cos(0.02), -Math.sin(0.02)],
  ribs: WING_RIBS,
  belly: 0.7,
});

const tailplane = (side: number): Surface => ({
  root: [side * 1.5, 0.05],
  axis: [side * Math.cos(0.03), -Math.sin(0.03)],
  ribs: [
    [0, 4.45, 6.95, 0.15],
    [0.25, 4.7, 7, 0.14],
    [1.75, 6.2, 7.35, 0.06],
    [2.05, 6.6, 7.4, 0.03],
  ],
});

const CANT = 0.42;
const fin = (side: number): Surface => ({
  root: [side * 1.5, 0.12],
  axis: [side * Math.sin(CANT), Math.cos(CANT)],
  ribs: [
    [0, 2.6, 5.75, 0.17],
    [2.25, 4.75, 6.25, 0.07],
    [2.55, 5.25, 6.3, 0.04],
  ],
});

/** Around an engine bay; four to a petal of its nozzle. */
const SEGMENTS = 48;

const nacelleHoop = (side: number, z: number, inset = 0, rake?: number) => {
  const [, x = 0, y = 0, width = 0, height = 0, power = 2, slope = 0] = interpolate(NACELLE, z);
  return hoop(
    { z, x: side * x, y, width: width - inset, top: height - inset, power, rake: rake ?? slope },
    SEGMENTS,
  );
};

/** A nozzle ring made of petals, with grooves between them. */
const petals = (side: number, z: number, radius: number, groove: number) => {
  const [x, y] = NOZZLE.centre;
  const ring = hoop({ z, x: side * x, y, width: radius, top: radius, power: 2 }, SEGMENTS);
  return {
    points: ring.points.map(([px, py, pz], i): Vec3 => {
      const scale = i % 4 === 0 ? 1 - groove : 1;
      return [side * x + (px - side * x) * scale, y + (py - y) * scale, pz];
    }),
  };
};

/** Skins an engine bay in one piece: up the intake, around its lip, aft, and into the nozzle. */
function engine(mesh: MeshBuilder, side: number) {
  const duct = [
    [-0.8, 0.28],
    [-1.6, 0.13],
    [-2.2, 0.05],
  ].map(([z = 0, inset = 0]) => nacelleHoop(side, z, inset));
  const lip = [
    nacelleHoop(side, -2.66, 0.025, 0.42),
    nacelleHoop(side, -2.7, 0.012),
    nacelleHoop(side, -2.68, 0, 0.42),
  ];
  const skin = refine(NACELLE.slice(1), 2).map(([z = 0]) => nacelleHoop(side, z));
  const outside = [
    [5.52, 0.6, 0],
    [5.6, 0.595, 0.035],
    [6.1, 0.575, 0.035],
    [6.5, 0.53, 0.035],
    [NOZZLE.centre[2], NOZZLE.radius + 0.015, 0.035],
  ];
  const inside = [
    [NOZZLE.centre[2], NOZZLE.radius - 0.01, 0],
    [6.4, 0.42, 0.05],
    [5.9, 0.37, 0.05],
    [5.3, 0.44, 0],
    [4.6, 0.46, 0],
  ];
  const nozzle = [...outside, ...inside].map(([z = 0, r = 0, groove = 0]) =>
    petals(side, z, r, groove),
  );
  const body = duct.length + lip.length + skin.length;
  mesh.loft([...duct, ...lip, ...skin, ...nozzle], (segment) => {
    if (segment < duct.length) return Material.Interior;
    if (segment < body - 1) return Material.Body;
    return segment < body + outside.length - 1 ? Material.Metal : Material.Exhaust;
  });
}

/** Builds a twin-engined, twin-tailed fighter, nose towards -z. */
export function buildJet(): AircraftMesh {
  const mesh = new MeshBuilder();
  mesh.hull({ centre: [0, 0.03], size: [1.02, 0.5], ends: [-8.5, -3, 2, 5.6] });
  for (const side of [-1, 1]) {
    mesh.hull({ centre: [side * 0.95, -0.17], size: [0.6, 0.6], ends: [-2.8, -2.4, 6, 9] });
  }

  mesh.loft(
    refine(FUSELAGE, 1).map(
      ([z = 0, width = 0, y = 0, top = 0, bottom = 0, power = 2, belly = 2]) =>
        hoop({ z, y, width, top, bottom, power, belly }, 44),
    ),
    Material.Body,
  );
  mesh.loft(
    [
      [-9.3, 0.008],
      [-8.8, 0.012],
      [-8.45, 0.02],
    ].map(([z = 0, r = 0]) => hoop({ z, y: -0.24, width: r, top: r }, 8)),
    Material.Metal,
  );
  addPilot(mesh, [0, 0.8, -4.75], 0.03);
  // Spine from the canopy to between the engines.
  mesh.fairing(
    refine(
      [
        [-2.9, 0, 0.42, 0.08, 0.1],
        [-2.3, 0, 0.4, 0.26, 0.34],
        [-1.2, 0, 0.36, 0.38, 0.42],
        [0.6, 0, 0.32, 0.37, 0.38],
        [2.4, 0, 0.26, 0.3, 0.29],
        [4.2, 0, 0.18, 0.2, 0.2],
        [5.7, 0, 0.1, 0.06, 0.08],
      ],
      2,
    ),
    Material.Body,
    { count: 20, power: 2.3 },
  );
  // Aerials above and below, and vanes that sense the airflow beside the nose.
  for (const [z = 0, y = 0, height = 0] of [
    [0.5, 0.68, 0.24],
    [-3.6, -0.55, -0.22],
    [1.2, -0.38, -0.2],
  ]) {
    const mast = [0, 0.2, 0.32, 0.36].map((aft, i) => [
      z + aft,
      0,
      y + (i === 0 ? 0 : height / 2),
      i % 3 === 0 ? 0.003 : 0.012,
      i === 0 ? 0.02 : Math.abs(height) / 2,
    ]);
    mesh.fairing(mast, Material.Interior);
  }
  for (const side of [-1, 1]) {
    mesh.fairing(
      [
        [-7.3, side * 0.36, -0.2, 0.004, 0.004],
        [-7.18, side * 0.36, -0.2, 0.05, 0.012],
        [-7.1, side * 0.36, -0.2, 0.05, 0.004],
      ],
      Material.Metal,
    );
  }

  for (const side of [-1, 1]) {
    engine(mesh, side);

    const main = wing(side);
    const inner = 2.35;
    const outer = 4.5;
    const aileron = mesh.hinge({
      ...hingeLine(main, HINGE, [inner, outer]),
      angle: ({ roll, pitch }) => -side * roll * 0.35 - pitch * 0.08,
    });
    mesh.loft(slab(main, [0, 1], [0.5, inner]), Material.Wing);
    mesh.loft(slab(main, [0, HINGE], [inner, outer]), Material.Wing);
    mesh.loft(slab(main, [HINGE + GAP / 6, 1], [inner + GAP, outer - GAP]), Material.Wing, aileron);
    mesh.loft(slab(main, [0, 1], [outer, 5.2]), Material.Wing);
    mesh.caster({
      root: onSurface(main, 0, 1.55),
      span: [side * 3.45, -0.07, 4.6],
      rootChord: 6.25,
      tipChord: 0.82,
    });

    // Wingtip rail, with a navigation light at its front.
    const tip = onSurface(main, 0, 5.2);
    const rail = [
      [1.5, 0.012],
      [1.6, 0.035],
      [1.85, 0.075],
      [3.2, 0.075],
      [3.5, 0.03],
    ].map(([z = 0, r = 0]) => hoop({ z, x: tip[0], y: tip[1], width: r, top: r }, 10));
    mesh.loft(rail, (segment) => (segment < 2 ? Material.Light : Material.Wing));

    // The boom carries the fin and the tailplane past the engine.
    mesh.loft(
      refine(
        [
          [2.6, 1.42, 0.02, 0.03],
          [3.6, 1.5, 0.15, 0.13],
          [5.2, 1.52, 0.15, 0.13],
          [6.2, 1.52, 0.1, 0.07],
          [6.5, 1.52, 0.03, 0.02],
        ],
        2,
      ).map(([z = 0, x = 0, width = 0, top = 0]) =>
        hoop({ z, x: side * x, y: 0.07, width, top, power: 3 }, 14),
      ),
      Material.Body,
    );

    const tail = tailplane(side);
    const stabilator = mesh.hinge({
      pivot: [side * 1.5, 0.05, 5.9],
      axis: [1, 0, 0],
      angle: ({ pitch, roll }) => -pitch * 0.3 - side * roll * 0.12,
    });
    mesh.loft(slab(tail, [0, 1], [0.08, 2.05]), Material.Wing, stabilator);
    mesh.caster({
      root: onSurface(tail, 0, 0),
      span: [side * 2.05, -0.06, 2.15],
      rootChord: 2.5,
      tipChord: 0.62,
    });

    const vertical = fin(side);
    const [low, high] = [0.35, 2.1];
    const rudder = mesh.hinge({
      ...hingeLine(vertical, HINGE, [low, high]),
      angle: ({ yaw }) => yaw * 0.4,
    });
    mesh.loft(slab(vertical, [0, 1], [0, low]), Material.Fin);
    mesh.loft(slab(vertical, [0, HINGE], [low, high]), Material.Fin);
    mesh.loft(slab(vertical, [HINGE + GAP / 6, 1], [low + GAP, high - GAP]), Material.Fin, rudder);
    mesh.loft(slab(vertical, [0, 1], [high, 2.55]), Material.Fin);
    mesh.caster({
      root: onSurface(vertical, 0, 0),
      span: [side * Math.sin(CANT) * 2.55, Math.cos(CANT) * 2.55, 2.65],
      rootChord: 3.15,
      tipChord: 1.05,
    });
  }

  mesh.layer(Material.Glass, [0, 0.8, -4.4], () =>
    mesh.loft(
      refine(CANOPY, 2).map(([z = 0, y = 0, width = 0, top = 0]) =>
        hoop({ z, y, width, top, power: 2.1 }, 36),
      ),
      Material.Glass,
    ),
  );
  mesh.layer(Material.Flame, [0, 0, 9], () => mesh.box(FLAME, Material.Flame));
  mesh.layer(Material.Vapour, [0, 0.5, 1], () => mesh.box(CONE, Material.Vapour));
  return mesh.finish();
}
