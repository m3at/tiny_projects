import { Uniform } from '../gpu/layout.ts';
import {
  compiled,
  drawingTo,
  effort,
  forgetGroups,
  pipelinesReady,
  RasterPipeline,
  type Resources,
} from '../gpu/pass.ts';
import { Recorder } from '../gpu/recorder.ts';
import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { smoothstep } from '../math.ts';
import { networkWgsl, type Weights } from '../model/network.ts';
import {
  approachShader,
  closeSurfaceShader,
  cloudMarchShader,
  cloudResolveShader,
  frameShader,
  plainSurfaceShader,
  postShader,
  surfaceShader,
} from '../shaders/index.ts';
import type { AircraftModel } from '../sim/airframe.ts';
import { GRAVITY } from '../sim/control.ts';
import { type AircraftPose, AircraftRenderer, OVERLAY } from './aircraft.ts';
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
import type { Quality } from './quality.ts';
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
/** Levels of the bloom pyramid, from a quarter of the resolution downwards. */
const BLOOM_LEVELS = 5;
/** Resolution that clouds are marched at, per axis and relative to the scene. */
const CLOUD_SCALE = 0.5;
/** Places too far away to see, for want of arches. */
const NOWHERE = Array(2).fill({ x: 1e9, z: 1e9, heading: 0 });
/** Resolution of the image of the aircraft in the water, relative to the scene. */
const MIRROR_SCALE = 0.5;
/** Up to this height in metres above the water, the aircraft and the camera see that image. */
const MIRROR_ALTITUDE = 70;
/** Below this height in metres of the camera, it shows how smoothly the waves move. */
const WAVE_ALTITUDE = 70;
/** Below this height in metres of the camera, ripples and the image of the aircraft in the water may show. */
const CLOSE_ALTITUDE = 250;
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

type PassName = 'march' | 'resolve' | 'accumulate' | 'present';
/** There is always one of the last three. */
type LaterPassName = 'approach' | 'plainSurface' | 'closeSurface' | 'surface';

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
  readonly recorder: Recorder;
  /** Conditions at the aircraft, a few frames behind. */
  readonly probe: Probe;
  readonly trail: Trail;
  /** Rain and lightning; `phenomena.lightning.heard` tells of thunder. */
  readonly phenomena: Phenomena;
  readonly meteors = new Meteors();
  readonly rare = new RareSights();
  readonly tempest = new Tempest();
  /** Images and seconds so far, and how many metres the wind has carried the clouds. */
  readonly clock = { index: 0, time: 0, drift: [0, 0] as [number, number] };
  readonly #device: GPUDevice;
  readonly #globals: Resources;
  readonly #frame: Uniform;
  /** For a camera that is as far below the water as the real one is above. */
  readonly #mirroredFrame: GPUBufferBinding;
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
    Partial<Record<LaterPassName, RasterPipeline>>;
  readonly #network: string;
  readonly #quality: Quality;
  #output: Size = [0, 0];
  #screen?: ReturnType<Renderer['allocateScreen']>;
  #targets?: ReturnType<Renderer['allocate']>;
  /** Targets of another resolution, whose last images the next one goes on from. */
  #carried?: ReturnType<Renderer['allocate']>;
  #completed?: Promise<void>;
  /** Effort of the pipelines that the first image needs, once they have compiled. */
  #begun = 0;
  #finished = false;
  /** Resolves when all that `complete` has left for the background has compiled, too. */
  rest?: Promise<void>;
  /** Images since the last camera cut. */
  #settled = 0;
  /** Whether the great storm was wanted in the last frame. */
  #stormy = false;
  #flush = true;
  #previous?: View;
  #weather = '';

  constructor(
    device: GPUDevice,
    outputFormat: GPUTextureFormat,
    weights: Weights,
    quality: Quality,
  ) {
    this.#device = device;
    this.#quality = quality;
    this.recorder = new Recorder(device);
    const samplers = createSamplers(device);
    this.#frame = new Uniform(device, frameShader, 'Frame');
    this.#mirroredFrame = this.#frame.another();
    this.#globals = { ...samplers, frame: this.#frame.binding };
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
      ...(quality.early
        ? { closeSurface: this.#surface(closeSurfaceShader) }
        : { surface: this.#surface(surfaceShader) }),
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
    this.ready = Promise.all([pipelinesReady(device), this.#clouds.baked]).then(() => {
      this.#begun = effort(device).done;
    });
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
      if (this.#targets) {
        this.#targets.destroy();
        this.#targets = undefined;
        forgetGroups();
      }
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
      w: number,
      h: number,
      format = HDR,
      dimension: GPUTextureViewDimension = '2d',
      sampleCount = 1,
    ): Target => {
      const size: Size = [Math.max(1, Math.ceil(w)), Math.max(1, Math.ceil(h))];
      const { TEXTURE_BINDING, TRANSIENT_ATTACHMENT = 0 } = GPUTextureUsage;
      const usage = sampleCount > 1 ? TRANSIENT_ATTACHMENT : TEXTURE_BINDING;
      const texture = this.#device.createTexture({
        size,
        format,
        sampleCount,
        usage: usage | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      textures.push(texture);
      return { view: texture.createView({ dimension }), size };
    };
    /** Multisampled, with contents that never leave tile memory, and take no other where browsers know that. */
    const solid = (w: number, h: number) => ({
      color: target(w, h, HDR, '2d', OVERLAY.multisample.count).view,
      depth: target(w, h, OVERLAY.depth, '2d', OVERLAY.multisample.count).view,
      final: target(w, h),
    });
    const destroy = () => {
      for (const texture of textures) texture.destroy();
    };
    return { target, solid, destroy };
  }

  private allocateScreen(size: Size) {
    const { solid, destroy } = this.#allocator();
    return { ...solid(...size), destroy };
  }

  private allocate([width, height]: Size) {
    const { target, solid, destroy } = this.#allocator();
    const whole = (format?: GPUTextureFormat) => target(width, height, format);
    const cloudy = (format?: GPUTextureFormat) =>
      target(width * CLOUD_SCALE, height * CLOUD_SCALE, format);
    return {
      // Every kind of texture adds to the time that Firefox takes to compile a pipeline, and the
      // surface pass uses arrays anyway.
      approach: target(width / APPROACH_TILE, height / APPROACH_TILE, 'rg32float', '2d-array'),
      mirror: solid(width * MIRROR_SCALE, height * MIRROR_SCALE),
      surface: whole(),
      surfaceDistance: whole('r32float'),
      march: cloudy(),
      marchDistance: cloudy('r32float'),
      // The march with the great storm or a plume of ash added.
      tempest: cloudy(),
      tempestDistance: cloudy('r32float'),
      clouds: [whole(), whole()] as const,
      cloudDistance: whole('r32float'),
      // In front of the clouds and behind them.
      weather: [cloudy().view, cloudy().view] as const,
      scene: [whole(), whole()] as const,
      bloom: Array.from(
        { length: BLOOM_LEVELS },
        (_, i) => target(width / 2 ** (i + 2), height / 2 ** (i + 2)).view,
      ),
      destroy,
    };
  }

  /** Where the right wingtip of an aircraft is: metres to the right and up. */
  tipOf(model: AircraftModel) {
    return this.#aircraft.tipOf(model);
  }

  #surface(shader: (network: string) => string) {
    return new RasterPipeline(this.#device, shader(this.#network), {
      vertex: 'surfaceVertex',
      fragment: 'drawSurface',
      targets: [HDR, 'r32float'],
    });
  }

  /** Share of the time from the start until `complete` resolves that has passed, going by what has compiled. */
  get progress() {
    const { asked, done } = effort(this.#device);
    const share = this.#quality.early ? 0.65 : 0.4;
    if (!this.#begun) return (share * done) / asked;
    if (this.#finished) return 1;
    return share + (1 - share) * ((done - this.#begun) / Math.max(asked - this.#begun, 1));
  }

  /** Compiles what the first image can do without, after what is submitted so far, as it holds up rendering. */
  complete() {
    this.#completed ??= this.#complete();
    return this.#completed;
  }

  async #complete() {
    await this.#device.queue.onSubmittedWorkDone();
    const { early } = this.#quality;
    const own = async (passes: Partial<Record<LaterPassName, RasterPipeline>>) => {
      Object.assign(this.#passes, await compiled(this.#device, passes));
    };
    const approach = new RasterPipeline(this.#device, approachShader, {
      fragment: 'approachLand',
      targets: ['rg32float'],
    });
    const surfaces = early
      ? {}
      : {
          plainSurface: this.#surface(plainSurfaceShader),
          closeSurface: this.#surface(closeSurfaceShader),
        };
    /** What a flight that begins over the open sea needs last, the most urgent first. */
    const later = [
      () => this.#cockpit.compile(),
      () => this.#spray.compile(),
      () => this.#world.compile(this.#terrain.survey.heights),
      async () => early && own({ surface: this.#surface(surfaceShader) }),
      () => this.phenomena.compile(),
      () => this.#canopy.compile(),
      () => this.#ash.compile(),
      () => this.#tempestField.compile(),
    ];
    await Promise.all([
      own({ approach, ...surfaces }),
      this.#cloudBounds.compile(),
      this.#terrain.compile(this.#globals),
      this.#glare.compile(),
      this.#aircraft.compile(),
      this.probe.compile(),
      ...(early ? [] : later.map((compile) => compile())),
    ]);
    // What was baked with them would hold up the first frames of the flight.
    await this.#device.queue.onSubmittedWorkDone();
    forgetGroups();
    this.#finished = true;
    if (early) this.rest = this.#compileInTurn(later);
  }

  /** One after the other leaves processors to the frames meanwhile. */
  async #compileInTurn(jobs: (() => Promise<unknown>)[]) {
    for (const compile of jobs) await compile();
  }

  /** Where the nearest gulls and the nearest large ship are, relative to the camera in metres. */
  get heard() {
    return this.#world.heard;
  }

  /** What the great storm and the plume of a volcano do to the air at a world position. */
  conditionsAt(position: View['position']): Conditions {
    const [x, y, z] = position;
    const storm = this.tempest.conditions([x - this.clock.drift[0], z - this.clock.drift[1]], y);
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

  render(view: View, scene: Scene, output: GPUTextureView, dt: number) {
    const screen = this.#screen;
    const targets = this.#targets;
    if (!screen || !targets) throw new Error('resize() must be called before render()');
    this.clock.time += dt;
    const wind: [number, number] = [scene.wind * 0.94, scene.wind * 0.33];
    this.clock.drift[0] += wind[0] * dt;
    this.clock.drift[1] += wind[1] * dt;

    const { tempest } = this;
    const cloudX = view.position[0] - this.clock.drift[0];
    const cloudZ = view.position[2] - this.clock.drift[1];
    if (scene.tempest) {
      const [dx = 0, , dz = 0] = scene.aircraft.offset;
      tempest.placeAhead([cloudX + dx, cloudZ + dz], scene.velocity);
    }
    this.recorder.paused = this.#flush;
    const { recorder } = this;
    const globals = this.#globals;
    const storm = tempest.centre && this.#tempestField;
    storm?.update(recorder, { ...globals, ...this.#clouds.views }, this.#flush);
    const wanted = scene.tempest > 0 && this.#tempestField.ready && !!this.#passes.surface;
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
    this.#clouds.update(recorder, globals, cloudX, cloudZ, this.#flush, shading, forming);
    this.#terrain.update(recorder, globals, view.position[0], view.position[2], this.#flush);
    const air = {
      moonlit: lighting(scene.sun, scene.moon).light === scene.moon,
      ozone: ozone(scene.sun, view.position[1])[0],
      index: this.clock.index,
      reset: this.#settled === 0,
    };
    this.#atmosphere.update(recorder, globals, this.#clouds.views, air);

    const world: Resources = {
      ...globals,
      ...this.#clouds.views,
      ...this.#atmosphere.views,
      ...this.#ocean.views,
      ...this.#terrain.views,
      ...this.trail.views,
      ...this.phenomena.views,
      ...this.#aircraft.views,
    };
    const { velocity, agility } = scene;
    const { offset, up, load } = scene.aircraft;
    const [vx, , vz] = velocity;
    const turn = (load * GRAVITY * (up[2] * vx - up[0] * vz)) / Math.max(vx * vx + vz * vz, 1);
    const intruder = {
      position: vec3.add(view.position, offset),
      velocity,
    };
    const aspect = screen.final.size[0] / screen.final.size[1];
    const countTrees = this.#world.update(
      recorder,
      world,
      { ...view, corner: Math.tan(view.fov / 2) * Math.hypot(1, aspect) },
      intruder,
      scene.sun[1],
      (x, z) => tempest.gloom([cloudX + x, cloudZ + z]),
      wind,
      this.clock.time,
    );
    // From high up nobody sees that the waves move in every other image only, where the sky does not change.
    const near = view.position[1] < WAVE_ALTITUDE;
    const moving = near || this.clock.index % 2 === 1 || this.#settled === 0;
    this.#ocean.update(recorder, globals, view.position, scene.wind, moving);
    const readProbe = this.probe.update(
      recorder,
      world,
      offset,
      velocity,
      turn,
      agility,
      view.position,
    );
    const draw = (
      name: string,
      pipeline: RasterPipeline | undefined,
      to: readonly GPUTextureView[],
      resources: Resources,
      more?: (pass: GPURenderPassEncoder) => void,
    ) => {
      const pass = recorder.render(name, drawingTo(to));
      pipeline?.blit(pass, { ...world, ...resources });
      more?.(pass);
      pass.end();
    };
    const passes = this.#passes;
    const now = this.clock.index % 2;
    const clouds = targets.clouds[now] as Target;
    const before = this.#carried ?? targets;
    const cloudHistory = before.clouds[1 - now] as Target;
    const sceneNow = targets.scene[now] as Target;
    const sceneHistory = before.scene[1 - now] as Target;
    const surfaceDistance = targets.surfaceDistance.view;

    const cloudBounds = this.#cloudBounds;
    cloudBounds.update(recorder, {
      ...world,
      resolvedClouds: cloudHistory.view,
      resolvedDistance: before.cloudDistance.view,
    });
    draw('land approach', passes.approach, [targets.approach.view], {});
    const { cloud, ground, sea } = this.probe;
    const { visible, offset: craft } = scene.aircraft;
    const water = sea.height - view.position[1];
    const height = Math.max(0, craft[1]) - water;
    const mirrored =
      visible && ground < 0 ? 1 - smoothstep(0.6 * MIRROR_ALTITUDE, MIRROR_ALTITUDE, height) : 0;
    const around = { speed: this.trail.speed, cloud, water, mirrored };
    this.#aircraft.setPose(scene.aircraft, around, screen.final.size, dt);
    if (mirrored > 0) {
      this.#drawMirror(view, water, targets, {
        ...world,
        resolvedClouds: cloudHistory.view,
        scene: sceneHistory.view,
      });
    }
    this.#drawSurface(view, scene, targets, {
      ...world,
      approach: targets.approach.view,
      mirror: targets.mirror.final.view,
      ...cloudBounds.views,
    });
    draw('cloud march', passes.march, [targets.march.view, targets.marchDistance.view], {
      surfaceDistance,
      ...cloudBounds.views,
    });
    const marched = { cloudColor: targets.march.view, cloudDistance: targets.marchDistance.view };
    const add = (march: RasterPipeline | undefined, views: Resources) => {
      const to = [targets.tempest.view, targets.tempestDistance.view] as const;
      draw('storm or ash', march, to, { ...marched, surfaceDistance, ...views });
      [marched.cloudColor, marched.cloudDistance] = to;
    };
    if (shading && tempest.presence > 0.25) add(this.#tempestField.march, shading.views);
    else if (this.#ash.shows(view, aspect)) add(this.#ash.march, {});
    draw('cloud resolve', passes.resolve, [clouds.view, targets.cloudDistance.view], {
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
    this.phenomena.draw(recorder, layers, { ...world, ...resolved });
    draw('image history', passes.accumulate, [sceneNow.view], {
      ...resolved,
      surfaceColor: targets.surface.view,
      weatherFront: layers[0],
      weatherBehind: layers[1],
      sceneHistory: sceneHistory.view,
    });

    if (scene.aircraft.visible) {
      this.#aircraft.reflect(recorder, world, this.#settled === 0);
    }
    const overlay = this.#beginSolid(screen, 'solid things');
    const overlaid = {
      ...world,
      ...resolved,
      scene: sceneNow.view,
    };
    this.#aircraft.drawBackdrop(overlay, overlaid);
    this.#world.draw(overlay, overlaid, screen.final.size);
    this.#aircraft.draw(overlay, overlaid, scene.aircraft.visible);
    const altitude = view.position[1] + scene.aircraft.offset[1];
    this.#spray.draw(overlay, overlaid, altitude, dt);
    this.#spray.drawSplash(overlay, overlaid, this.trail);
    this.#world.drawGlows(overlay, overlaid);
    if (scene.aircraft.visible) this.#aircraft.drawTranslucent(overlay, overlaid);
    overlay.end();

    this.#glare.update(recorder, globals, screen.final.view, targets.bloom);
    const { rain, hail } = this.phenomena;
    this.#canopy.update(Math.max(rain, 0.6 * hail, this.trail.splashing), this.probe.cloud, dt);
    const developed = {
      scene: screen.final.view,
      bloom: targets.bloom[0] as GPUTextureView,
      exposureScale: this.#glare.exposureScale,
    };
    // All in one pass, as storing and loading an image of this size takes long.
    draw('image output', passes.present, [output], developed, (pass) => {
      if (scene.inside) {
        this.#canopy.draw(pass, { ...world, ...developed }, scene.aircraft, vec3.length(velocity));
      }
      if (scene.cockpit) this.#cockpit.draw(pass, this.#output, scene.cockpit);
    });

    recorder.submit();
    readProbe();
    countTrees();
    if (this.#carried) {
      this.#carried.destroy();
      this.#carried = undefined;
      forgetGroups();
    }

    this.#previous = { ...view, position: [...view.position] };
    this.clock.index++;
    this.#settled++;
    this.#flush = false;
  }

  /** Begins a pass of triangles whose samples end up in the final image. */
  #beginSolid({ color, depth, final }: ReturnType<Renderer['allocate']>['mirror'], name: string) {
    return this.recorder.render(name, {
      colorAttachments: [
        { view: color, resolveTarget: final.view, loadOp: 'clear', storeOp: 'discard' },
      ],
      depthStencilAttachment: {
        view: depth,
        depthClearValue: 0,
        depthLoadOp: 'clear',
        depthStoreOp: 'discard',
      },
    });
  }

  /** The aircraft as calm water, which is at the height `water` relative to the camera, would mirror it. */
  #drawMirror(
    { position, right, up, forward, fov }: View,
    water: number,
    { mirror, surface }: ReturnType<Renderer['allocate']>,
    resources: Resources,
  ) {
    const flip = ([x, y, z]: Vec3): Vec3 => [x, -y, z];
    const tan = Math.tan(fov / 2);
    const [width, height] = surface.size;
    this.#frame.set(
      {
        // One axis has to point the other way for outlines to turn the same way as before.
        right: vec3.scale(flip(right), (-tan * width) / height),
        up: vec3.scale(flip(up), tan),
        forward: flip(forward),
        altitude: position[1] + 2 * water,
      },
      this.#mirroredFrame,
    );
    const pass = this.#beginSolid(mirror, 'aircraft mirrored');
    this.#aircraft.drawMirrored(pass, { ...resources, frame: this.#mirroredFrame });
    pass.end();
  }

  /** Sky, land and sea, with all that is rare only where it may show. */
  #drawSurface(
    view: View,
    { sun, moon, wind }: Scene,
    { surface, surfaceDistance }: ReturnType<Renderer['allocate']>,
    resources: Resources,
  ) {
    const pass = this.recorder.render(
      'land and sea',
      drawingTo([surface.view, surfaceDistance.view]),
    );
    const [width, height] = surface.size;
    const { surface: whole, plainSurface, closeSurface } = this.#passes;
    const plain = (view.position[1] < CLOSE_ALTITUDE ? undefined : plainSurface) ?? closeSurface;
    const { light } = lighting(sun, moon);
    if (!plain || !whole || this.tempest.presence) {
      (whole ?? plain)?.blit(pass, resources);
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
    const cloudX = x - this.clock.drift[0];
    const cloudZ = z - this.clock.drift[1];
    const i = (this.clock.index % 16) + 1;
    const dilation = this.tempest.dilation([cloudX, cloudZ], y, nightfall(scene.sun));
    // Lightning looks no stronger than without it. The power is for the display curve, which is
    // steeper on a brighter ground.
    const dimmed = ([lx, ly, lz, brightness]: Phenomena['flash']) =>
      [lx, ly, lz, brightness / dilation ** 1.25] as const;
    const { volcano } = this.#ash;
    this.#frame.set({
      ...current,
      time: this.clock.time,
      dt,
      index: this.clock.index,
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
      cloudMotion: [wind[0] * dt, 0, wind[1] * dt],
      worldCamera: [x % WORLD_WRAP, z % WORLD_WRAP],
      size: targets.surface.size,
      jitter: [halton(i, 2) - 0.5, halton(i, 3) - 0.5],
      cloudSize: targets.march.size,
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
  }
}
