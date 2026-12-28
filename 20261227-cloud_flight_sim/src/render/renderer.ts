import { uniformData } from '../gpu/layout.ts';
import { pipelinesReady, RasterPipeline, type Resources } from '../gpu/pass.ts';
import { Profiler } from '../gpu/profiler.ts';
import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { networkWgsl, type Weights } from '../model/network.ts';
import {
  approachShader,
  cloudMarchShader,
  cloudResolveShader,
  frameShader,
  plainSurfaceShader,
  postShader,
  surfaceShader,
} from '../shaders/index.ts';
import { type AircraftPose, AircraftRenderer } from './aircraft.ts';
import { AshPlume } from './ash.ts';
import { Atmosphere } from './atmosphere.ts';
import { Canopy } from './canopy.ts';
import { capFrom } from './caps.ts';
import { exposureFor, galacticAxes, lighting, nightfall, ozone } from './celestial.ts';
import { WORLD_WRAP } from './clipmap.ts';
import { CloudBounds } from './cloud-bounds.ts';
import { CloudField } from './cloud-field.ts';
import { type CockpitImage, CockpitRenderer } from './cockpit.ts';
import { Glare } from './glare.ts';
import { Meteors } from './meteors.ts';
import { Ocean } from './ocean.ts';
import { Phenomena } from './phenomena.ts';
import { Probe } from './probe.ts';
import { RareSights } from './rare.ts';
import { archesAround, partition, rareAround, regionOf } from './regions.ts';
import { createLayerKernels, createSamplers, createVolumeKernels } from './resources.ts';
import { Spray } from './spray.ts';
import { type Conditions, Tempest } from './tempest.ts';
import { TempestField } from './tempest-field.ts';
import { Terrain } from './terrain.ts';
import { Trail } from './trail.ts';
import { World } from './world.ts';

const HDR: GPUTextureFormat = 'rgba16float';
/** Resolution that clouds are marched at, per axis and relative to the scene. */
const CLOUD_SCALE = 0.5;
/** Places too far away to see, for want of arches. */
const NOWHERE = Array(2).fill({ x: 1e9, z: 1e9, heading: 0 });
/** Mirrors terrain.wgsl. */
const APPROACH_TILE = 4;

export type View = {
  /** World position in metres (double precision), +y up. */
  position: Vec3;
  right: Vec3;
  up: Vec3;
  forward: Vec3;
  /** Vertical field of view in radians. */
  fov: number;
};

export type Scene = {
  sun: Vec3;
  moon: Vec3;
  aircraft: AircraftPose;
  /** Of the aircraft, in m/s. */
  velocity: Vec3;
  /** Acceleration in its hardest turns, in m/s². */
  agility: number;
  coverage: number;
  /** 0 fair weather, 1 towering storm cells. */
  storm: number;
  cirrus: number;
  /** 1 when the great storm stands in the way, 0 without it. */
  tempest: number;
  /** Wind speed in m/s; drives both waves and cloud drift. */
  wind: number;
  /** Whether the camera is behind the canopy. */
  inside: boolean;
  cockpit?: CockpitImage;
};

type PassName = 'surface' | 'march' | 'resolve' | 'accumulate' | 'present';

type Size = [number, number];
type Target = { view: GPUTextureView; size: Size };

function halton(index: number, base: number) {
  let result = 0;
  let f = 1;
  for (let i = index; i > 0; i = Math.floor(i / base)) {
    f /= base;
    result += f * (i % base);
  }
  return result;
}

export class Renderer {
  /** Resolves when `render` can be used. */
  readonly ready: Promise<void>;
  readonly profiler: Profiler;
  /** Conditions at the aircraft, a few frames behind. */
  readonly probe: Probe;
  readonly trail: Trail;
  /** Rain and lightning; `phenomena.lightning.heard` tells of thunder. */
  readonly phenomena: Phenomena;
  readonly meteors = new Meteors();
  readonly rare = new RareSights();
  readonly tempest = new Tempest();
  readonly #device: GPUDevice;
  readonly #globals: Resources;
  readonly #frame;
  readonly #frameBuffer: GPUBuffer;
  readonly #atmosphere: Atmosphere;
  readonly #clouds: CloudField;
  readonly #cloudBounds: CloudBounds;
  readonly #tempestField: TempestField;
  readonly #ash: AshPlume;
  readonly #terrain: Terrain;
  readonly #ocean: Ocean;
  readonly #aircraft: AircraftRenderer;
  readonly #glare: Glare;
  readonly #spray: Spray;
  readonly #world: World;
  readonly #canopy: Canopy;
  readonly #cockpit: CockpitRenderer;
  readonly #passes: Record<PassName, RasterPipeline> &
    Partial<Record<'approach' | 'plainSurface', RasterPipeline>>;
  readonly #network: string;
  #output: Size = [0, 0];
  #screen?: ReturnType<Renderer['allocateScreen']>;
  #targets?: ReturnType<Renderer['allocate']>;
  /** Targets of another resolution, whose last images the next one goes on from. */
  #carried?: ReturnType<Renderer['allocate']>;
  #completed?: Promise<void>;
  #index = 0;
  #time = 0;
  /** Images since the last camera cut. */
  #settled = 0;
  /** Whether the great storm was wanted in the last frame. */
  #stormy = false;
  #flush = true;
  #previous?: View;
  #drift: [number, number] = [0, 0];
  #weather = '';

  constructor(device: GPUDevice, outputFormat: GPUTextureFormat, weights: Weights) {
    this.#device = device;
    this.profiler = new Profiler(device);
    const samplers = createSamplers(device);
    this.#frame = uniformData(frameShader, 'frame');
    this.#frameBuffer = device.createBuffer({
      size: this.#frame.buffer.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.#globals = { ...samplers, frame: { buffer: this.#frameBuffer } };
    const volumes = createVolumeKernels(device);
    const layers = createLayerKernels(device);
    this.#atmosphere = new Atmosphere(device, volumes);
    this.#clouds = new CloudField(device, samplers, volumes);
    this.#cloudBounds = new CloudBounds(device);
    this.#tempestField = new TempestField(device);
    this.#ash = new AshPlume(device);
    this.#terrain = new Terrain(device, layers, volumes);
    this.#ocean = new Ocean(device, layers);
    this.probe = new Probe(device);
    this.trail = new Trail(device);
    this.phenomena = new Phenomena(device);
    this.#aircraft = new AircraftRenderer(device);
    this.#glare = new Glare(device);
    this.#spray = new Spray(device);
    this.#world = new World(device);
    this.#canopy = new Canopy(device, outputFormat);
    this.#cockpit = new CockpitRenderer(device, outputFormat);

    const network = networkWgsl(weights);
    this.#network = network;
    this.#passes = {
      surface: new RasterPipeline(device, surfaceShader(network), {
        vertex: 'surfaceVertex',
        fragment: 'drawSurface',
        targets: [HDR, 'r32float'],
      }),
      march: new RasterPipeline(device, cloudMarchShader(network), {
        fragment: 'marchClouds',
        targets: [HDR, 'r32float'],
      }),
      resolve: new RasterPipeline(device, cloudResolveShader, {
        fragment: 'resolveClouds',
        targets: [HDR, 'r32float'],
      }),
      accumulate: new RasterPipeline(device, postShader, {
        fragment: 'accumulate',
        targets: [HDR],
      }),
      present: new RasterPipeline(device, postShader, {
        fragment: 'present',
        targets: [outputFormat],
      }),
    };
    this.ready = Promise.all([pipelinesReady(device), this.#clouds.baked]).then(() => {});
  }

  /**
   * Sets the output size, that of the image of all that is made of triangles, and the internal resolution
   * the scene is rendered at before upscaling. Clouds are marched at `CLOUD_SCALE` of the latter per axis. Only
   * a new output size starts the accumulated picture over.
   */
  resize(output: Size, solid: Size, internal: Size) {
    if (this.#screen?.final.size.join() !== solid.join()) {
      this.#screen?.destroy();
      this.#screen = this.allocateScreen(solid);
    }
    if (this.#output.join() !== output.join()) {
      this.#output = output;
      this.#targets?.destroy();
      this.#targets = undefined;
      this.#settled = 0;
    }
    // Nothing has been drawn at a resolution that is given up at once.
    if (this.#carried) this.#targets?.destroy();
    else this.#carried = this.#targets;
    this.#targets = this.allocate(internal);
    this.#cloudBounds.resize(this.#targets.march.size, this.#targets.surface.size);
  }

  /** Makes targets that are destroyed together. */
  #allocator() {
    const textures: GPUTexture[] = [];
    const target = (
      label: string,
      w: number,
      h: number,
      format = HDR,
      dimension: GPUTextureViewDimension = '2d',
    ): Target => {
      const size: Size = [Math.max(1, Math.ceil(w)), Math.max(1, Math.ceil(h))];
      const texture = this.#device.createTexture({
        label,
        size,
        format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      textures.push(texture);
      return { view: texture.createView({ dimension }), size };
    };
    const destroy = () => {
      for (const texture of textures) texture.destroy();
    };
    return { textures, target, destroy };
  }

  private allocateScreen(size: Size) {
    const { textures, target, destroy } = this.#allocator();
    const { color, depth } = this.#aircraft.createAttachments(size);
    textures.push(color, depth);
    return {
      multisampled: { color: color.createView(), depth: depth.createView() },
      final: target('final', ...size),
      destroy,
    };
  }

  private allocate([width, height]: Size) {
    const { textures, target, destroy } = this.#allocator();
    const bloom = this.#glare.createLevels([width, height]);
    textures.push(...bloom);
    const pair = (label: string) => [target(label, width, height), target(label, width, height)];
    return {
      // Every kind of texture adds to the time that Firefox takes to compile a pipeline, and the
      // surface pass uses arrays anyway.
      approach: target(
        'approach',
        width / APPROACH_TILE,
        height / APPROACH_TILE,
        'rg32float',
        '2d-array',
      ),
      surface: target('surface', width, height),
      surfaceDistance: target('surface distance', width, height, 'r32float'),
      march: target('cloud march', width * CLOUD_SCALE, height * CLOUD_SCALE),
      marchDistance: target(
        'cloud march distance',
        width * CLOUD_SCALE,
        height * CLOUD_SCALE,
        'r32float',
      ),
      // The march with the great storm or a plume of ash added.
      tempest: target('tempest', width * CLOUD_SCALE, height * CLOUD_SCALE),
      tempestDistance: target(
        'tempest distance',
        width * CLOUD_SCALE,
        height * CLOUD_SCALE,
        'r32float',
      ),
      clouds: pair('clouds') as [Target, Target],
      cloudDistance: target('cloud distance', width, height, 'r32float'),
      weather: [
        target('weather in front', width * CLOUD_SCALE, height * CLOUD_SCALE),
        target('weather behind', width * CLOUD_SCALE, height * CLOUD_SCALE),
      ].map(({ view }) => view) as [GPUTextureView, GPUTextureView],
      scene: pair('scene') as [Target, Target],
      bloom: bloom.map((level) => level.createView()),
      destroy,
    };
  }

  /** Compiles what the first image can do without, after what is submitted so far, as it holds up rendering. */
  complete() {
    this.#completed ??= this.#complete();
    return this.#completed;
  }

  async #complete() {
    await this.#device.queue.onSubmittedWorkDone();
    const approach = new RasterPipeline(this.#device, approachShader, {
      fragment: 'approachLand',
      targets: ['rg32float'],
    });
    const plainSurface = new RasterPipeline(this.#device, plainSurfaceShader(this.#network), {
      vertex: 'surfaceVertex',
      fragment: 'drawSurface',
      targets: [HDR, 'r32float'],
    });
    const compiled = pipelinesReady(this.#device).then(() => {
      Object.assign(this.#passes, { approach, plainSurface });
    });
    await Promise.all([
      compiled,
      this.#cloudBounds.compile(),
      this.#terrain.compile(this.#globals),
      this.#glare.compile(),
      this.#aircraft.compile(),
      this.probe.compile(),
      this.#spray.compile(),
      this.#world.compile(this.#terrain.survey.heights),
      this.#canopy.compile(),
      this.#cockpit.compile(),
      this.#ash.compile(),
      this.phenomena.compile(),
      this.#tempestField.compile(),
    ]);
  }

  /** Where the nearest gulls and the nearest large ship are, relative to the camera in metres. */
  get heard() {
    return this.#world.heard;
  }

  /** What the great storm and the plume of a volcano do to the air at a world position. */
  conditionsAt(position: View['position']): Conditions {
    const [x, y, z] = position;
    const storm = this.tempest.conditions([x - this.#drift[0], z - this.#drift[1]], y);
    const ash = this.#ash.conditions(position);
    return {
      ...storm,
      turbulence: Math.max(storm.turbulence, ash.turbulence),
      updraught: storm.updraught + ash.updraught,
    };
  }

  /** Discards temporal history and refreshes all cached volumes, e.g. after a camera cut. */
  cut() {
    this.#settled = 0;
    this.#flush = true;
  }

  /** Cuts, and starts noise, waves and wind over, so that the same scene renders the same way. */
  restart() {
    this.cut();
    this.#index = 0;
    this.#time = 0;
    this.#drift = [0, 0];
    this.phenomena.lightning.clear();
    this.meteors.clear();
  }

  render(view: View, scene: Scene, output: GPUTextureView, dt: number) {
    const screen = this.#screen;
    const targets = this.#targets;
    if (!screen || !targets) throw new Error('resize() must be called before render()');
    this.#time += dt;
    const wind: [number, number] = [scene.wind * 0.94, scene.wind * 0.33];
    const driftStep: [number, number] = [wind[0] * dt, wind[1] * dt];
    this.#drift[0] += driftStep[0];
    this.#drift[1] += driftStep[1];

    const { tempest } = this;
    const cloudX = view.position[0] - this.#drift[0];
    const cloudZ = view.position[2] - this.#drift[1];
    if (scene.tempest) {
      const [dx = 0, , dz = 0] = scene.aircraft.offset;
      tempest.placeAhead([cloudX + dx, cloudZ + dz], scene.velocity);
    }
    this.profiler.paused = this.#flush;
    const encoder = this.#device.createCommandEncoder();
    const globals = this.#globals;
    const storm = tempest.centre && this.#tempestField;
    storm?.update(encoder, { ...globals, ...this.#clouds.views }, this.profiler, this.#flush);
    const wanted = scene.tempest > 0 && this.#tempestField.ready;
    // Time stands still in a pause, and weather chosen there shows at once.
    if (dt === 0 && wanted !== this.#stormy) this.cut();
    this.#stormy = wanted;
    tempest.advance(dt, wanted, this.#flush);
    if (!scene.tempest && !tempest.presence) tempest.centre = undefined;

    const weather = [scene.coverage, scene.storm, tempest.centre].join();
    if (weather !== this.#weather) {
      this.#weather = weather;
      this.#clouds.invalidate();
    }

    this.phenomena.update(
      [cloudX, view.position[1], cloudZ],
      view.forward,
      scene,
      dt,
      tempest,
      this.#flush,
    );
    this.meteors.update(view.forward, dt);
    this.#ash.update(view.position, wind, 1 - Math.min(tempest.presence * 4, 1));
    this.#writeFrame(view, scene, targets, dt, wind);
    this.trail.upload(view.position, wind);
    const shading = tempest.presence > 0 ? storm?.shading : undefined;
    const forming = tempest.presence > 0 && tempest.presence < 1;
    this.#clouds.update(
      encoder,
      globals,
      cloudX,
      cloudZ,
      this.profiler,
      this.#flush,
      shading,
      forming,
    );
    this.#terrain.update(
      encoder,
      globals,
      view.position[0],
      view.position[2],
      this.profiler,
      this.#flush,
    );
    const air = {
      moonlit: lighting(scene.sun, scene.moon).light === scene.moon,
      ozone: ozone(scene.sun, view.position[1])[0],
      reset: this.#settled === 0,
    };
    this.#atmosphere.update(encoder, globals, this.#clouds.views, air, this.profiler);

    const world: Resources = {
      ...globals,
      ...this.#clouds.views,
      ...this.#atmosphere.views,
      ...this.#ocean.views,
      ...this.#terrain.views,
      ...this.trail.views,
      ...this.phenomena.views,
    };
    const { velocity, agility } = scene;
    const { offset } = scene.aircraft;
    const intruder = {
      position: vec3.add(view.position, offset),
      velocity,
    };
    const aspect = screen.final.size[0] / screen.final.size[1];
    this.#world.update(
      encoder,
      world,
      { ...view, corner: Math.tan(view.fov / 2) * Math.hypot(1, aspect) },
      intruder,
      scene.sun[1],
      (x, z) => tempest.gloom([cloudX + x, cloudZ + z]),
      wind,
      this.#time,
      this.profiler,
    );
    this.#ocean.update(encoder, globals, view.position, scene.wind, this.profiler);
    const readProbe = this.probe.update(encoder, world, offset, velocity, agility);
    const draw = (
      name: PassName | 'approach',
      to: GPUTextureView[],
      resources: Resources,
      more?: (pass: GPURenderPassEncoder) => void,
    ) => {
      const pass = encoder.beginRenderPass({
        colorAttachments: to.map((v) => ({ view: v, loadOp: 'clear', storeOp: 'store' })),
        ...this.profiler.mark(name),
      });
      this.#passes[name]?.blit(pass, { ...world, ...resources });
      more?.(pass);
      pass.end();
    };

    const now = this.#index % 2;
    const clouds = targets.clouds[now] as Target;
    const before = this.#carried ?? targets;
    const cloudHistory = before.clouds[1 - now] as Target;
    const sceneNow = targets.scene[now] as Target;
    const sceneHistory = before.scene[1 - now] as Target;
    const surfaceDistance = targets.surfaceDistance.view;

    const cloudBounds = this.#cloudBounds;
    cloudBounds.update(
      encoder,
      {
        ...world,
        resolvedClouds: cloudHistory.view,
        resolvedDistance: before.cloudDistance.view,
      },
      this.profiler,
    );
    draw('approach', [targets.approach.view], {});
    this.#drawSurface(encoder, view, scene, targets, {
      ...world,
      approach: targets.approach.view,
      ...cloudBounds.views,
    });
    draw('march', [targets.march.view, targets.marchDistance.view], {
      surfaceDistance,
      ...cloudBounds.views,
    });
    const marched = { cloudColor: targets.march.view, cloudDistance: targets.marchDistance.view };
    if (storm && shading && tempest.presence > 0.25) {
      const to = [targets.tempest.view, targets.tempestDistance.view];
      storm.draw(encoder, to, { ...world, ...marched, surfaceDistance }, this.profiler);
      marched.cloudColor = targets.tempest.view;
      marched.cloudDistance = targets.tempestDistance.view;
    } else if (this.#ash.shows(view, aspect)) {
      const to = [targets.tempest.view, targets.tempestDistance.view];
      this.#ash.draw(encoder, to, { ...world, ...marched, surfaceDistance }, this.profiler);
      marched.cloudColor = targets.tempest.view;
      marched.cloudDistance = targets.tempestDistance.view;
    }
    draw('resolve', [clouds.view, targets.cloudDistance.view], {
      ...marched,
      surfaceDistance,
      cloudHistory: cloudHistory.view,
    });
    const resolved = {
      surfaceDistance,
      resolvedClouds: clouds.view,
      resolvedDistance: targets.cloudDistance.view,
    };
    const { weather: layers } = targets;
    this.phenomena.draw(encoder, layers, { ...world, ...resolved }, this.profiler);
    draw('accumulate', [sceneNow.view], {
      ...resolved,
      surfaceColor: targets.surface.view,
      weatherFront: layers[0],
      weatherBehind: layers[1],
      sceneHistory: sceneHistory.view,
    });

    if (scene.aircraft.visible) {
      this.#aircraft.reflect(encoder, world, this.#settled === 0, this.profiler);
    }
    this.#aircraft.setPose(
      scene.aircraft,
      this.trail.speed,
      this.probe.cloud,
      screen.final.size,
      dt,
    );
    const overlay = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: screen.multisampled.color,
          resolveTarget: screen.final.view,
          loadOp: 'clear',
          storeOp: 'discard',
        },
      ],
      depthStencilAttachment: {
        view: screen.multisampled.depth,
        depthClearValue: 0,
        depthLoadOp: 'clear',
        depthStoreOp: 'discard',
      },
      ...this.profiler.mark('aircraft'),
    });
    const overlaid = {
      ...world,
      ...this.#aircraft.views,
      ...resolved,
      scene: sceneNow.view,
    };
    this.#aircraft.drawBackdrop(overlay, overlaid);
    this.#world.draw(overlay, overlaid, screen.final.size);
    this.#aircraft.draw(overlay, overlaid, scene.aircraft.visible);
    const altitude = view.position[1] + scene.aircraft.offset[1];
    this.#spray.draw(overlay, overlaid, altitude, dt);
    this.#world.drawGlows(overlay, overlaid);
    if (scene.aircraft.visible) this.#aircraft.drawTranslucent(overlay, overlaid);
    overlay.end();

    this.#glare.update(encoder, globals, screen.final.view, targets.bloom, this.profiler);
    const { rain, hail } = this.phenomena;
    this.#canopy.update(Math.max(rain, 0.6 * hail), this.probe.cloud, dt);
    const developed = {
      scene: screen.final.view,
      bloom: targets.bloom[0] as GPUTextureView,
      exposureScale: this.#glare.exposureScale,
    };
    // All in one pass, as storing and loading an image of this size takes long.
    draw('present', [output], developed, (pass) => {
      if (scene.inside) {
        this.#canopy.draw(pass, { ...world, ...developed }, scene.aircraft, vec3.length(velocity));
      }
      if (scene.cockpit) this.#cockpit.draw(pass, this.#output, scene.cockpit);
    });

    const readTimings = this.profiler.resolve(encoder);
    this.#device.queue.submit([encoder.finish()]);
    readTimings();
    readProbe();
    this.#carried?.destroy();
    this.#carried = undefined;

    this.#previous = { ...view, position: [...view.position] };
    this.#index++;
    this.#settled++;
    this.#flush = false;
  }

  /** Sky, land and sea, with all that is rare only where it may show. */
  #drawSurface(
    encoder: GPUCommandEncoder,
    view: View,
    { sun, moon, wind }: Scene,
    { surface, surfaceDistance }: ReturnType<Renderer['allocate']>,
    resources: Resources,
  ) {
    const pass = encoder.beginRenderPass({
      colorAttachments: [surface, surfaceDistance].map((to) => ({
        view: to.view,
        loadOp: 'clear',
        storeOp: 'store',
      })),
      ...this.profiler.mark('surface'),
    });
    const [width, height] = surface.size;
    const { surface: whole, plainSurface: plain } = this.#passes;
    const { light } = lighting(sun, moon);
    if (!plain || this.tempest.presence) {
      whole.blit(pass, resources);
    } else {
      const regions = rareAround(view.position, light, wind, this.#ash.volcano)
        .map((box) => regionOf(view, width / height, box))
        .filter((region) => region !== undefined);
      for (const { within, at } of partition(regions, width, height)) {
        pass.setScissorRect(at[0], at[1], at[2] - at[0], at[3] - at[1]);
        (within ? whole : plain).blit(pass, resources);
      }
    }
    pass.end();
  }

  #writeFrame(
    view: View,
    scene: Scene,
    targets: ReturnType<Renderer['allocate']>,
    dt: number,
    wind: [number, number],
  ) {
    const basis = (v: View) => {
      const tan = Math.tan(v.fov / 2);
      const [w, h] = targets.surface.size;
      return {
        right: vec3.scale(v.right, (tan * w) / h),
        up: vec3.scale(v.up, tan),
        forward: v.forward,
      };
    };
    const previous = this.#previous ?? view;
    const current = basis(view);
    const before = basis(previous);
    const [x, y, z] = view.position;
    const cloudX = x - this.#drift[0];
    const cloudZ = z - this.#drift[1];
    const jitter = (index: number) => {
      const i = (index % 16) + 1;
      return [halton(i, 2) - 0.5, halton(i, 3) - 0.5];
    };
    const dilation = this.tempest.dilation([cloudX, cloudZ], y, nightfall(scene.sun));
    // Lightning looks no stronger than without it. The power is for the display curve, which is
    // steeper on a brighter ground.
    const dimmed = ([lx, ly, lz, brightness]: Phenomena['flash']) =>
      [lx, ly, lz, brightness / dilation ** 1.25] as const;
    const { volcano } = this.#ash;
    this.#frame.set({
      ...current,
      time: this.#time,
      dt,
      index: this.#index,
      prevRight: before.right,
      prevUp: before.up,
      prevForward: before.forward,
      altitude: Math.max(y, 1),
      exposure: exposureFor(scene.sun, scene.moon) * dilation,
      reset: 1 / (this.#settled + 1),
      motion: [x - previous.position[0], y - previous.position[1], z - previous.position[2]],
      pixelAngle: (2 * Math.tan(view.fov / 2)) / targets.surface.size[1],
      sun: scene.sun,
      moon: scene.moon,
      ...lighting(scene.sun, scene.moon),
      ozone: ozone(scene.sun, y),
      ...galacticAxes(scene.sun),
      ...this.meteors.uniforms,
      rare: this.rare.uniforms(scene.sun),
      coverage: scene.coverage,
      cloudCamera: [cloudX % WORLD_WRAP, cloudZ % WORLD_WRAP],
      cirrusCamera: [cloudX / 1000, cloudZ / 1000],
      cloudMotion: [wind[0] * dt, wind[1] * dt],
      worldCamera: [x % WORLD_WRAP, z % WORLD_WRAP],
      size: targets.surface.size,
      jitter: jitter(this.#index),
      cloudSize: targets.march.size,
      cloudJitter: jitter(this.#index),
      cirrus: scene.cirrus,
      cap: this.tempest.centre ? [0, 0, 0, 0] : capFrom(view.position),
      storm: scene.storm,
      windSpeed: scene.wind,
      wind,
      volcano: volcano
        ? [volcano.x - x, volcano.z - z, volcano.radius, volcano.harbour]
        : [0, 0, 0, 0],
      arches: [...archesAround(x, z), ...NOWHERE]
        .slice(0, 2)
        .map((arch) => [arch.x - x, arch.z - z, Math.sin(arch.heading), -Math.cos(arch.heading)]),
      ash: this.#ash.strength,
      tempest: this.tempest.uniform([cloudX, cloudZ]),
      flash: dimmed(this.phenomena.flash),
      glows: this.phenomena.glows.map(dimmed),
      channels: this.phenomena.channels,
    });
    this.#device.queue.writeBuffer(this.#frameBuffer, 0, this.#frame.buffer);
  }
}
