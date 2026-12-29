import { Uniform } from '../gpu/layout.ts';
import { createMemory, createStorageTexture } from '../gpu/memory.ts';
import {
  ComputeKernel,
  compiled,
  OVER,
  type RasterOptions,
  RasterPipeline,
  type Resources,
} from '../gpu/pass.ts';
import type { Recorder } from '../gpu/recorder.ts';
import type { Affine } from '../linear/affine.ts';
import * as affine from '../linear/affine.ts';
import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { ramp } from '../math.ts';
import { aircraftShader, contrailShader, reflectionsShader } from '../shaders/index.ts';
import { AIRFRAMES, type AircraftModel, type Airframe, MODELS } from '../sim/airframe.ts';
import { buildJet, CONE, flameBounds, NOZZLE, VAPOUR } from './aircraft-jet.ts';
import {
  type AircraftMesh,
  type Deflection,
  deflect,
  Material,
  VERTEX_FLOATS,
} from './aircraft-mesh.ts';
import { buildPropeller } from './aircraft-propeller.ts';
import { buildScooper } from './aircraft-scooper.ts';
import { buildSeaplane } from './aircraft-seaplane.ts';
import { TRAIL_PIECES, TRAIL_POINTS } from './trail.ts';

export type AircraftPose = {
  model: AircraftModel;
  /** Position relative to the camera, in metres. */
  offset: Vec3;
  right: Vec3;
  up: Vec3;
  forward: Vec3;
  /** Propeller angle in radians. */
  spin: number;
  visible: boolean;
  /** Reheat in [0, 1]; the propeller aircraft ignores it. */
  afterburner: number;
  /** Stick and rudder in [-1, 1], signed like the pilot's inputs. */
  controls: Deflection;
  /** Load factor in g, which condenses vapour over the wings. */
  load: number;
  /** How deep the hull is in the water, 1 afloat at rest. */
  immersion: number;
};

/** Size of the panorama that the skin mirrors. Eight rows are rendered per frame. */
const PANORAMA = [192, 64] as const;
/** Seconds it takes to get wet inside a cloud or in the sea, and to dry again. */
const WET = { soak: 2, dry: 14 };
const DIPPED = { soak: 0.15, dry: 16 };
const SAMPLES = 4;
const HDR: GPUTextureFormat = 'rgba16float';
const DEPTH: GPUTextureFormat = 'depth32float';
/** Load factors at which vapour starts and is fully developed. */
const VAPOUR_LOAD = { from: 4.5, to: 9.5 };
/** Speeds in m/s between which the vapour cone builds up, and between which it is shed again. */
const CONE_SPEED = { build: [283, 300], shed: [308, 326] } as const;

/** What else is drawn into the aircraft's pass has to agree on this. */
export const OVERLAY = {
  targets: [{ format: HDR, blend: OVER }],
  depth: DEPTH,
  multisample: { count: SAMPLES },
};
/** Two vertices per step along a strand. */
const STRAND_VERTICES = ((TRAIL_POINTS - 1) * TRAIL_PIECES + 1) * 2;

/** How the triangles of a mesh are drawn, whatever they stand for. */
const SURFACE = {
  vertex: 'aircraftVertex',
  buffers: [
    {
      arrayStride: VERTEX_FLOATS * 4,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x4' },
      ],
    },
  ],
  multisample: OVERLAY.multisample,
  primitive: { cullMode: 'back' },
} satisfies Partial<RasterOptions>;

const BUILDERS: Record<AircraftModel, () => AircraftMesh> = {
  propeller: buildPropeller,
  seaplane: buildSeaplane,
  scooper: buildScooper,
  jet: buildJet,
};

type Model = AircraftMesh & { vertexBuffer: GPUBuffer; indexBuffer: GPUBuffer };

/** Moves on towards how wet the surroundings make something. */
const soaked = (wet: number, target: number, { soak, dry }: typeof WET, dt: number) =>
  wet + (target - wet) * (1 - Math.exp(-dt / (target > wet ? soak : dry)));

/** Draws the aircraft over the finished scene with hardware multisampling. */
export class AircraftRenderer {
  readonly views: Resources;
  readonly #device: GPUDevice;
  readonly #models = new Map<AircraftModel, Model>();
  readonly #uniform: Uniform;
  /** The same as seen from below the water, where a mirrored camera is. */
  readonly #mirrored: GPUBufferBinding;
  readonly #backdrop: RasterPipeline;
  readonly #pipeline: RasterPipeline;
  /** What the first image does without. */
  #additions?: Record<'glass' | 'volumes' | 'contrails', RasterPipeline> & {
    reflect: ComputeKernel;
  };
  #model: Model;
  #wet = 0;
  #soaked = 0;
  #layers: AircraftMesh['layers'] = [];

  constructor(device: GPUDevice) {
    this.#device = device;
    this.#model = this.#load('propeller');
    // Building a mesh takes long enough to be felt when switching aircraft in flight.
    // Safari cannot tell when it is idle.
    const later = globalThis.requestIdleCallback ?? setTimeout;
    for (const name of MODELS) later(() => this.#load(name));
    this.#uniform = new Uniform(device, aircraftShader, 'Aircraft');
    this.#mirrored = this.#uniform.another();
    this.views = {
      aircraft: this.#uniform.binding,
      reflections: createStorageTexture(device, PANORAMA).createView(),
    };

    this.#backdrop = new RasterPipeline(device, aircraftShader, {
      fragment: 'sceneBackdrop',
      targets: [HDR],
      multisample: OVERLAY.multisample,
      depthStencil: { format: DEPTH, depthWriteEnabled: false, depthCompare: 'always' },
    });
    this.#pipeline = new RasterPipeline(device, aircraftShader, {
      ...SURFACE,
      // Without blending, the GPU shades only what ends up visible.
      targets: [HDR],
      fragment: 'aircraftFragment',
      depthStencil: { format: DEPTH, depthWriteEnabled: true, depthCompare: 'greater' },
    });
  }

  /** For all but the first image. */
  async compile() {
    const glass = new RasterPipeline(this.#device, aircraftShader, {
      ...SURFACE,
      targets: OVERLAY.targets,
      fragment: 'aircraftFragment',
      depthStencil: { format: DEPTH, depthWriteEnabled: true, depthCompare: 'greater' },
    });
    const volumes = new RasterPipeline(this.#device, aircraftShader, {
      ...SURFACE,
      targets: OVERLAY.targets,
      fragment: 'volumeFragment',
      depthStencil: { format: DEPTH, depthWriteEnabled: false, depthCompare: 'greater' },
    });
    const reflect = new ComputeKernel(this.#device, reflectionsShader, 'reflectionsMain');
    const contrails = new RasterPipeline(this.#device, contrailShader, {
      vertex: 'contrailVertex',
      fragment: 'contrailFragment',
      targets: OVERLAY.targets,
      multisample: OVERLAY.multisample,
      primitive: { topology: 'triangle-strip' },
      depthStencil: { format: DEPTH, depthWriteEnabled: false, depthCompare: 'greater' },
    });
    this.#additions = await compiled(this.#device, { glass, volumes, reflect, contrails });
  }

  /** Refreshes a part of the panorama, or all of it at once. */
  reflect(recorder: Recorder, world: Resources, whole: boolean) {
    if (!this.#additions) return;
    const pass = recorder.compute('aircraft reflections');
    const { reflections } = this.views as { reflections: GPUTextureView };
    const [width, height] = PANORAMA;
    const rows = whole ? height / 8 : 1;
    this.#additions.reflect.dispatch(
      pass,
      { ...world, reflectionsOut: reflections },
      width / 8,
      rows,
    );
    pass.end();
  }

  /**
   * `speed` is in m/s, `cloud` the density of the cloud around the aircraft, and `water` the height of the sea
   * below it, relative to the camera, which `mirrored` tells how clearly to mirror it, from 0 to 1.
   */
  setPose(
    pose: AircraftPose,
    { speed, cloud, water, mirrored }: Record<'speed' | 'cloud' | 'water' | 'mirrored', number>,
    output: [number, number],
    dt: number,
  ) {
    this.#model = this.#load(pose.model);
    const { hinges, casters, hulls, layers, propellers, blades } = this.#model;
    const { right, up, forward, offset } = pose;
    const airframe: Affine = [right, up, vec3.negate(forward), offset];
    const vapour = ramp(VAPOUR_LOAD.from, VAPOUR_LOAD.to, pose.load);
    const jet = pose.model === 'jet';
    const afterburner = jet ? pose.afterburner : 0;
    const { build, shed } = CONE_SPEED;
    const cone = jet ? ramp(...build, speed) * (1 - ramp(...shed, speed)) : 0;
    this.#wet = soaked(this.#wet, Math.min(cloud * 6, 1), WET, dt);
    this.#soaked = soaked(this.#soaked, pose.immersion > 0 ? 1 : 0, DIPPED, dt);
    const { hull }: Airframe = AIRFRAMES[pose.model];
    const parts = (at: Affine) =>
      [at, ...hinges.map((h) => affine.multiply(at, deflect(h, pose.controls)))].map(
        affine.columns,
      );
    this.#uniform.set({
      parts: parts(airframe),
      casters: casters.map(({ root, span, rootChord, tipChord }) => ({
        root,
        rootChord,
        span,
        tipChord,
      })),
      casterCount: casters.length,
      hulls,
      hullCount: hulls.length,
      wet: this.#wet,
      volumes: [flameBounds(afterburner), VAPOUR, CONE],
      nozzle: [...NOZZLE.centre, NOZZLE.radius],
      output,
      spin: pose.spin,
      afterburner,
      vapour,
      cone,
      model: MODELS.indexOf(pose.model),
      propellers,
      blades,
      cloud,
      soaked: this.#soaked,
      water,
      mirrored,
      hull: hull ? [hull.keel, hull.waterline, hull.beam / 2, hull.step] : [0, 0, 0, 0],
      hullEnds: hull ? [hull.bow, hull.stern] : [0, 0],
    });
    if (mirrored > 0) {
      const [x, y, z] = offset;
      const below: Vec3 = [x, y - 2 * water, z];
      this.#uniform.set({ parts: parts([right, up, vec3.negate(forward), below]) }, this.#mirrored);
    }

    // Nearer layers have to come later.
    const strength: Partial<Record<number, number>> = {
      [Material.Flame]: afterburner,
      [Material.Vapour]: vapour + cone,
    };
    const distance = ({ centre }: AircraftMesh['layers'][number]) =>
      vec3.length(affine.transform(airframe, centre));
    this.#layers = layers
      .filter(({ kind }) => (strength[kind] ?? 1) > 0)
      .sort((a, b) => distance(b) - distance(a));
  }

  /** Where the right wingtip of an aircraft is: metres to the right and up. */
  tipOf(name: AircraftModel) {
    return this.#load(name).tip;
  }

  /** Draws what the water mirrors, for a camera below it. */
  drawMirrored(pass: GPURenderPassEncoder, resources: Resources) {
    const mirrored = { ...resources, aircraft: this.#mirrored };
    this.#drawOpaque(pass, mirrored);
    this.drawTranslucent(pass, mirrored);
  }

  /** Draws the scene that everything else goes over. */
  drawBackdrop(pass: GPURenderPassEncoder, resources: Resources) {
    this.#backdrop.blit(pass, resources);
  }

  /** Draws the solid parts of the aircraft and its contrails. */
  draw(pass: GPURenderPassEncoder, resources: Resources, visible: boolean) {
    if (visible) this.#drawOpaque(pass, resources);
    if (this.#additions) {
      this.#additions.contrails.bind(pass, resources);
      const { propellers, blades } = this.#model;
      // Two wingtips and two engines along the path, then the blades of each propeller.
      pass.draw(STRAND_VERTICES, 4 + blades * propellers.length);
    }
  }

  #drawOpaque(pass: GPURenderPassEncoder, resources: Resources) {
    const { vertexBuffer, indexBuffer, opaqueCount } = this.#model;
    pass.setVertexBuffer(0, vertexBuffer);
    pass.setIndexBuffer(indexBuffer, 'uint32');
    this.#pipeline.bind(pass, resources);
    pass.drawIndexed(opaqueCount);
  }

  /** Comes after everything else in the pass, since glass writes depth. */
  drawTranslucent(pass: GPURenderPassEncoder, resources: Resources) {
    if (!this.#additions) return;
    const { glass, volumes } = this.#additions;
    const { vertexBuffer, indexBuffer } = this.#model;
    pass.setVertexBuffer(0, vertexBuffer);
    pass.setIndexBuffer(indexBuffer, 'uint32');
    for (const { kind, count, first } of this.#layers) {
      const volume = kind === Material.Flame || kind === Material.Vapour;
      (volume ? volumes : glass).bind(pass, resources);
      pass.drawIndexed(count, 1, first);
    }
  }

  #load(name: AircraftModel): Model {
    const loaded = this.#models.get(name);
    if (loaded) return loaded;
    const mesh = BUILDERS[name]();
    const upload = (data: AircraftMesh['vertices'] | AircraftMesh['indices'], usage: number) => {
      const { buffer } = createMemory(this.#device, data.byteLength, usage);
      this.#device.queue.writeBuffer(buffer, 0, data);
      return buffer;
    };
    const model = {
      ...mesh,
      vertexBuffer: upload(mesh.vertices, GPUBufferUsage.VERTEX),
      indexBuffer: upload(mesh.indices, GPUBufferUsage.INDEX),
    };
    this.#models.set(name, model);
    return model;
  }
}
