import { Exposure } from './app/exposure.ts';
import { Earth } from './earth/earth.ts';
import { airShader, backdropShader } from './earth/shaders.ts';
import { Uniform } from './gpu/layout.ts';
import { createMemory, createStorageTexture } from './gpu/memory.ts';
import {
  ComputeKernel,
  drawingTo,
  pipelinesReady,
  type RasterOptions,
  RasterPipeline,
  type Resources,
} from './gpu/pass.ts';
import { Recorder } from './gpu/recorder.ts';
import { bake, startingAt } from './gpu/work.ts';
import { cross, normalize, scale, subtract, type Vec3 } from './linear/vec3.ts';
import accumulate from './shaders/accumulate.wgsl?raw';
import celestial from './shaders/celestial.wgsl?raw';
import frameSource from './shaders/frame.wgsl?raw';
import milkyWay from './shaders/milky_way.wgsl?raw';
import noise from './shaders/noise.wgsl?raw';
import panorama from './shaders/panorama.wgsl?raw';
import post from './shaders/post.wgsl?raw';
import stars from './shaders/stars.wgsl?raw';
import sun from './shaders/sun.wgsl?raw';
import { EARTH_RADIUS } from './sim/earth.ts';
import { skyFrame, sunAndMoon } from './sim/sky.ts';
import { loadStars } from './sky/stars.ts';
import { Things } from './things/things.ts';
import { DEPTH_FORMAT, SAMPLES, SCENE_FORMAT, type View, type World } from './world.ts';

const HDR: GPUTextureFormat = 'rgba16float';
const FACE = 64;
const PANORAMA = [48, 48, 7];
/** Illuminance of the sun above the air, in the units of radiance that all shaders share. */
const SUNLIGHT = 10;
const MOONLIGHT = SUNLIGHT / 4e5;
const MOON_RADIUS = 1737.4e3;
const BLOOM_LEVELS = 7;
const WRAP = 16384;
/** Pixels of the map of the Milky Way, and of the parts it is painted in. */
const GALAXY = 2048;
const GALAXY_PART = 512;

/** Right, up and forward of the six faces of the panorama, as panorama.wgsl reads them. */
const FACES: readonly [Vec3, Vec3, Vec3][] = [
  [
    [0, 0, 1],
    [0, 1, 0],
    [1, 0, 0],
  ],
  [
    [0, 0, -1],
    [0, 1, 0],
    [-1, 0, 0],
  ],
  [
    [1, 0, 0],
    [0, 0, -1],
    [0, 1, 0],
  ],
  [
    [1, 0, 0],
    [0, 0, 1],
    [0, -1, 0],
  ],
  [
    [-1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ],
  [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, -1],
  ],
];

export type Look = {
  held: number;
  dark: number;
  bloom: number;
  grain: number;
  vignette: number;
  saturation: number;
  contrast: number;
  warmth: number;
  heldZoom: number;
};
export const LOOK: Look = {
  held: 0,
  dark: 0,
  bloom: 0.045,
  grain: 0.022,
  vignette: 0.28,
  saturation: 1.18,
  contrast: 1.12,
  warmth: 0,
  heldZoom: 1,
};

const halton = (i: number, base: number) => {
  let [f, r, n] = [1, 0, i];
  while (n > 0) {
    f /= base;
    r += f * (n % base);
    n = Math.floor(n / base);
  }
  return r;
};

/** Camera basis with `right` and `up` as long as the tangent of half the field of view. */
function basisOf({ forward, up, fov }: View, aspect: number) {
  const f = normalize(forward);
  const right = normalize(cross(f, up));
  // On an upright screen, a wider lens keeps the subject in the picture.
  const t = Math.tan(fov / 2) * Math.max(1, (1.3 / aspect) ** 0.6);
  return { forward: f, right: scale(right, t * aspect), up: scale(cross(right, f), t) };
}

export class Renderer {
  readonly recorder: Recorder;
  readonly exposure: Exposure;
  readonly look: Look = { ...LOOK };
  /** Pixels of the backdrop per pixel of the display, in one direction. */
  backdropScale = 0.66;
  /**
   * Whether the exposure is measured with the glow around whatever is bright. The scenes of the film were composed that
   * way. Without it, a small thing in the sun before black space comes out right, which visitors look at a lot.
   */
  meterGlow = true;
  readonly #device: GPUDevice;
  readonly #canvas: HTMLCanvasElement;
  readonly #context: GPUCanvasContext;
  readonly #format: GPUTextureFormat;
  readonly #earth: Earth;
  readonly #things: Things;
  readonly #frame: Uniform;
  readonly #faceFrames: GPUBufferBinding[];
  readonly #look: Uniform;
  readonly #faceExposures: GPUBufferBinding;
  readonly #samplers: Resources;
  readonly #milkyWay: GPUTexture;
  readonly #panorama: { faces: GPUTexture; maps: GPUTexture[] };
  readonly #pipelines;
  #stars?: { buffer: GPUBufferBinding; count: number };
  #targets?: ReturnType<Renderer['createTargets']>;
  #backdrop?: ReturnType<Renderer['createBackdrop']>;
  /** Which of the two held pictures `look.held` shows, if there is one of this size. */
  #held?: 0 | 1;
  #index = 0;
  #since = 0;
  #previous?: { eye: Vec3; basis: ReturnType<typeof basisOf>; exposure: number };
  #hold = false;

  /** `small` takes a third of the memory, for phones. */
  constructor(device: GPUDevice, canvas: HTMLCanvasElement, small = false) {
    this.#device = device;
    this.#canvas = canvas;
    this.#context = canvas.getContext('webgpu') as GPUCanvasContext;
    this.#format = navigator.gpu.getPreferredCanvasFormat();
    this.#context.configure({ device, format: this.#format });
    this.recorder = new Recorder(device);
    this.#earth = new Earth(device, { small });
    this.#things = new Things(device, { small });
    this.#frame = new Uniform(device, frameSource, 'Frame');
    this.#faceFrames = FACES.map(() => this.#frame.another());
    this.#faceExposures = createMemory(device, 6 * 16, GPUBufferUsage.UNIFORM);
    this.#look = new Uniform(device, post, 'Look');
    this.exposure = new Exposure(device);
    const sampler = (addressMode: GPUAddressMode) =>
      device.createSampler({
        magFilter: 'linear',
        minFilter: 'linear',
        mipmapFilter: 'linear',
        addressModeU: addressMode,
        addressModeV: addressMode,
        addressModeW: addressMode,
      });
    this.#samplers = { linearClamp: sampler('clamp-to-edge'), linearRepeat: sampler('repeat') };
    this.#milkyWay = createStorageTexture(
      device,
      small ? [GALAXY / 2, GALAXY / 2] : [GALAXY, GALAXY],
    );
    this.#panorama = {
      faces: device.createTexture({
        size: [FACE, FACE, 6],
        format: HDR,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      }),
      maps: [0, 1].map(() =>
        device.createTexture({
          size: PANORAMA,
          format: HDR,
          usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
        }),
      ),
    };

    const program = (...parts: string[]) => [frameSource, ...parts].join('\n');
    const postShader = program(post);
    const add = { srcFactor: 'one', dstFactor: 'one' } as const;
    /** What shines from infinitely far away. */
    const sky: Omit<RasterOptions, 'fragment'> = {
      targets: [{ format: SCENE_FORMAT, blend: { color: add, alpha: add } }],
      primitive: { topology: 'triangle-strip' },
      multisample: { count: SAMPLES },
      depthStencil: {
        format: DEPTH_FORMAT,
        depthCompare: 'greater-equal',
        depthWriteEnabled: false,
      },
    };
    this.#pipelines = {
      backdrop: new RasterPipeline(device, program(noise, celestial, airShader, backdropShader), {
        fragment: 'backdrop',
        targets: [HDR, 'r32float'],
      }),
      galaxy: new ComputeKernel(device, program(noise, milkyWay), 'bakeMilkyWay'),
      accumulate: new RasterPipeline(device, program(accumulate), {
        fragment: 'accumulate',
        targets: [HDR],
      }),
      blur: new ComputeKernel(device, program(panorama), 'blurPanorama'),
      showBackdrop: new RasterPipeline(device, postShader, {
        fragment: 'showBackdrop',
        targets: [SCENE_FORMAT],
        multisample: { count: SAMPLES },
        depthStencil: { format: DEPTH_FORMAT, depthCompare: 'always', depthWriteEnabled: false },
      }),
      stars: new RasterPipeline(device, program(stars), {
        vertex: 'starVertex',
        fragment: 'starFragment',
        ...sky,
      }),
      sun: new RasterPipeline(device, program(airShader, sun), {
        vertex: 'sunVertex',
        fragment: 'sunFragment',
        ...sky,
      }),
      bloomSeed: new RasterPipeline(device, postShader, { fragment: 'bloomSeed', targets: [HDR] }),
      bloomDown: new RasterPipeline(device, postShader, { fragment: 'bloomDown', targets: [HDR] }),
      bloomUp: new RasterPipeline(device, postShader, {
        fragment: 'bloomUp',
        targets: [
          {
            format: HDR,
            blend: {
              color: { srcFactor: 'constant', dstFactor: 'one-minus-constant' },
              alpha: { srcFactor: 'constant', dstFactor: 'one-minus-constant' },
            },
          },
        ],
      }),
      present: new RasterPipeline(device, postShader, {
        vertex: 'presentVertex',
        fragment: 'present',
        targets: [this.#format],
      }),
      meter: new ComputeKernel(device, postShader, 'meter'),
    };
  }

  /** Loads and bakes everything that the first image needs. */
  async load() {
    const [list] = await Promise.all([
      loadStars(SUNLIGHT),
      this.#things.load(),
      pipelinesReady(this.#device),
    ]);
    const buffer = createMemory(this.#device, list.byteLength, GPUBufferUsage.STORAGE);
    this.#device.queue.writeBuffer(buffer.buffer, 0, list);
    this.#stars = { buffer, count: list.length / 4 };
    this.#paintGalaxy();
    await this.#earth.bake();
    await pipelinesReady(this.#device);
  }

  get #galaxyView() {
    this.#galaxy ??= this.#milkyWay.createView();
    return this.#galaxy;
  }
  #galaxy?: GPUTextureView;

  #paintGalaxy() {
    const side = this.#milkyWay.width / GALAXY_PART;
    const steps = Array.from({ length: side ** 2 }, (_, i) => [
      (i % side) * GALAXY_PART,
      Math.floor(i / side) * GALAXY_PART,
    ]);
    bake(
      this.#device,
      'galaxy',
      steps.map(([x = 0, y = 0]) => (pass) => {
        const resources = { ...startingAt(this.#device, x, y, 0), milkyWayOut: this.#galaxyView };
        this.#pipelines.galaxy.dispatch(pass, resources, GALAXY_PART / 8, GALAXY_PART / 8);
      }),
    );
  }

  createTargets(width: number, height: number) {
    const device = this.#device;
    const { RENDER_ATTACHMENT, TEXTURE_BINDING } = GPUTextureUsage;
    const target = (
      size: number[],
      format: GPUTextureFormat,
      more: Partial<GPUTextureDescriptor> = {},
    ) =>
      device.createTexture({ size, format, usage: RENDER_ATTACHMENT | TEXTURE_BINDING, ...more });
    const bloomSizes = Array.from({ length: BLOOM_LEVELS }, (_, i) =>
      [width, height].map((n) => Math.max(n >> (i + 1), 2)),
    );
    const textures = {
      history: [0, 1].map(() => target([width, height], HDR)),
      samples: target([width, height], SCENE_FORMAT, {
        sampleCount: SAMPLES,
        usage: RENDER_ATTACHMENT | (GPUTextureUsage.TRANSIENT_ATTACHMENT ?? 0),
      }),
      depth: target([width, height], DEPTH_FORMAT, {
        sampleCount: SAMPLES,
        usage: RENDER_ATTACHMENT | (GPUTextureUsage.TRANSIENT_ATTACHMENT ?? 0),
      }),
      scene: target([width, height], SCENE_FORMAT),
      bloom: bloomSizes.map((size) => target(size, HDR)),
      held: [0, 1].map(() => target([width, height], this.#format)),
    };
    const views = {
      history: textures.history.map((t) => t.createView()),
      samples: textures.samples.createView(),
      depth: textures.depth.createView(),
      scene: textures.scene.createView(),
      bloom: textures.bloom.map((t) => t.createView()),
      held: textures.held.map((t) => t.createView()),
    };
    const destroy = () => {
      for (const texture of Object.values(textures).flat()) texture.destroy();
    };
    return { width, height, views, destroy };
  }

  /** What the backdrop is drawn to. Its size may change at any moment, and nothing that is on the screen depends on it. */
  createBackdrop(width: number, height: number) {
    const scale = this.backdropScale;
    const size = [width, height].map((n) => Math.max(Math.round(n * scale), 8));
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    const [color, distance] = ([HDR, 'r32float'] as const).map((format) =>
      this.#device.createTexture({ size, format, usage }),
    ) as [GPUTexture, GPUTexture];
    const destroy = () => {
      color.destroy();
      distance.destroy();
    };
    return { size, scale, color: color.createView(), distance: distance.createView(), destroy };
  }

  /** Keeps the picture that is on the screen now, for `look.held` to dissolve from. Call before the next image. */
  hold() {
    this.#hold = true;
  }

  /** Draws the world at the size that the canvas has. */
  render(world: World) {
    const { width, height } = this.#canvas;
    let targets = this.#targets;
    const resized = targets?.width !== width || targets.height !== height;
    if (!targets || resized) {
      targets?.destroy();
      targets = this.createTargets(width, height);
      this.#targets = targets;
      this.#since = 0;
      this.#held = undefined;
    }
    let backdrop = this.#backdrop;
    if (!backdrop || resized || backdrop.scale !== this.backdropScale) {
      backdrop?.destroy();
      backdrop = this.createBackdrop(width, height);
      this.#backdrop = backdrop;
    }
    const { views } = targets;
    const { recorder } = this;
    const p = this.#pipelines;
    // Without an image of this size, there is nothing to hold.
    if (this.#hold && this.#since > 0) {
      // The scene of the last image is still there, and what it was dissolving from.
      const next = this.#held === 0 ? 1 : 0;
      const pass = recorder.render('hold', drawingTo([views.held[next] as GPUTextureView]));
      p.present.blit(pass, {
        ...this.#samplers,
        frame: this.#frame.binding,
        look: this.#look.binding,
        scene: views.scene,
        bloom: views.bloom[0] as GPUTextureView,
        heldPicture: views.held[1 - next] as GPUTextureView,
      });
      pass.end();
      this.#held = next;
      recorder.submit();
    }
    this.#hold = false;

    const cut = world.cut || this.#since === 0;
    if (cut) this.#since = 0;
    const exposure = this.exposure.update(world.dt, cut);
    this.#writeFrames(world, width, height, backdrop.size, exposure);
    const index = this.#index;
    const frame = this.#frame.binding;
    const shared: Resources = {
      ...this.#samplers,
      ...this.#earth.resources,
      milkyWayMap: this.#galaxyView,
      frame,
    };
    // What the sea mirrors is one image old.
    const maps = this.#panoramaViews();
    const now = index % 2;
    shared.panoramaMap = maps.maps[1 - now] as GPUTextureView;
    this.#earth.prepare(recorder, world, shared);

    const draw = p.backdrop;
    const pass = recorder.render('backdrop', drawingTo([backdrop.color, backdrop.distance]));
    draw.blit(pass, shared);
    pass.end();

    const faces = cut ? [0, 1, 2, 3, 4, 5] : [index % 6];
    for (const face of faces) {
      this.#device.queue.writeBuffer(
        this.#faceExposures.buffer,
        face * 16,
        new Float32Array([exposure]),
      );
    }
    for (const face of faces) {
      const facePass = recorder.render('panorama', {
        colorAttachments: [
          {
            view: this.#panorama.faces.createView({
              baseArrayLayer: face,
              arrayLayerCount: 1,
              dimension: '2d',
            }),
            loadOp: 'clear',
            storeOp: 'store',
          },
          { view: this.#faceDistance(), loadOp: 'clear', storeOp: 'discard' },
        ],
      });
      draw.blit(facePass, { ...shared, frame: this.#faceFrames[face] as GPUBufferBinding });
      facePass.end();
    }
    const blur = recorder.compute('panorama');
    p.blur.dispatch(
      blur,
      {
        frame,
        faces: maps.faces,
        faceExposures: this.#faceExposures,
        panoramaOut: maps.maps[now] as GPUTextureView,
        panoramaBefore: maps.maps[1 - now] as GPUTextureView,
      },
      6,
      6,
      7,
    );
    blur.end();
    shared.panoramaMap = maps.maps[now] as GPUTextureView;

    const history = views.history[now] as GPUTextureView;
    const average = recorder.render('accumulate', drawingTo([history]));
    p.accumulate.blit(average, {
      ...this.#samplers,
      frame,
      backdropColor: backdrop.color,
      backdropDistance: backdrop.distance,
      backdropHistory: views.history[1 - now] as GPUTextureView,
    });
    average.end();

    this.#things.prepare(recorder, world, shared);
    const main = recorder.render('things', {
      colorAttachments: [
        { view: views.samples, resolveTarget: views.scene, loadOp: 'clear', storeOp: 'discard' },
      ],
      depthStencilAttachment: {
        view: views.depth,
        depthClearValue: 0,
        depthLoadOp: 'clear',
        depthStoreOp: 'discard',
      },
    });
    p.showBackdrop.blit(main, { scene: history });
    if (this.#stars) {
      p.stars.bind(main, {
        ...this.#samplers,
        frame,
        starList: this.#stars.buffer,
        backdropImage: history,
      });
      main.draw(4, this.#stars.count);
    }
    p.sun.bind(main, { ...shared, backdropImage: history });
    main.draw(4);
    this.#things.draw(main, world, shared);
    main.end();

    this.#bloom(views.scene, views.bloom);
    this.exposure.measure(recorder, p.meter, {
      ...this.#samplers,
      bloomSource: this.meterGlow ? (views.bloom[1] as GPUTextureView) : views.scene,
    });
    this.#look.set({ ...this.look, held: this.#held === undefined ? 0 : this.look.held });
    const last = recorder.render(
      'present',
      drawingTo([this.#context.getCurrentTexture().createView()]),
    );
    p.present.blit(last, {
      ...this.#samplers,
      frame,
      look: this.#look.binding,
      scene: views.scene,
      bloom: views.bloom[0] as GPUTextureView,
      heldPicture: views.held[this.#held ?? 0] as GPUTextureView,
    });
    last.end();
    recorder.submit();
    this.exposure.read();
    this.#index++;
    this.#since++;
  }

  /** Resolves once the graphics card has nothing left to do. */
  idle() {
    return this.#device.queue.onSubmittedWorkDone();
  }

  /** How many images there have been since the last cut. */
  get settled() {
    return this.#since;
  }

  #views?: { faces: GPUTextureView; maps: GPUTextureView[] };
  #panoramaViews() {
    const dimension = '2d-array';
    this.#views ??= {
      faces: this.#panorama.faces.createView({ dimension }),
      maps: this.#panorama.maps.map((m) => m.createView({ dimension })),
    };
    return this.#views;
  }

  #distance?: GPUTextureView;
  #faceDistance() {
    this.#distance ??= this.#device
      .createTexture({
        size: [FACE, FACE],
        format: 'r32float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      })
      .createView();
    return this.#distance;
  }

  #bloom(scene: GPUTextureView, levels: GPUTextureView[]) {
    const p = this.#pipelines;
    let source = scene;
    for (const [i, level] of levels.entries()) {
      const pass = this.recorder.render('bloom', drawingTo([level]));
      (i ? p.bloomDown : p.bloomSeed).blit(pass, { ...this.#samplers, bloomSource: source });
      pass.end();
      source = level;
    }
    for (let i = levels.length - 2; i >= 0; i--) {
      const pass = this.recorder.render('bloom', {
        colorAttachments: [{ view: levels[i] as GPUTextureView, loadOp: 'load', storeOp: 'store' }],
      });
      pass.setBlendConstant([0.62, 0.62, 0.62, 0.62]);
      p.bloomUp.blit(pass, { ...this.#samplers, bloomSource: levels[i + 1] as GPUTextureView });
      pass.end();
    }
  }

  #writeFrames(world: World, width: number, height: number, small: number[], exposure: number) {
    const { view, days } = world;
    const { eye } = view;
    const fromCentre: Vec3 = [eye[0], eye[1] + EARTH_RADIUS, eye[2]];
    const radius = Math.hypot(...fromCentre);
    const { moonDistance } = sunAndMoon(days, fromCentre);
    const basis = basisOf(view, width / height);
    const before = this.#previous;
    const phase = (this.#index % 16) + 1;
    const [vernal, quarter] = skyFrame(days);
    const values = {
      ...basis,
      time: world.time % 3600,
      dt: world.dt,
      index: this.#index,
      prevRight: before?.basis.right ?? basis.right,
      prevUp: before?.basis.up ?? basis.up,
      prevForward: before?.basis.forward ?? basis.forward,
      exposure,
      prevExposure: before?.exposure ?? exposure,
      reset: 1 / (1 + this.#since),
      motion: before ? subtract(eye, before.eye) : [0, 0, 0],
      pixelAngle: (2 * Math.hypot(...basis.up)) / height,
      origin: scale(eye, -1),
      // Without the loss of adding a large radius: (r² - R²) / (r + R).
      altitude:
        (eye[0] ** 2 + eye[2] ** 2 + eye[1] * (eye[1] + 2 * EARTH_RADIUS)) /
        (radius + EARTH_RADIUS),
      zenith: scale(fromCentre, 1 / radius),
      days,
      sun: world.sun,
      sunlight: SUNLIGHT,
      moon: world.moon,
      moonlight:
        MOONLIGHT *
        Math.max(
          (1 - world.sun.reduce((s, x, i) => s + x * (world.moon[i] as number), 0)) / 2,
          0,
        ) **
          1.5,
      wrapped: eye.map((x) => ((x % WRAP) + WRAP) % WRAP),
      moonRadius: MOON_RADIUS / moonDistance,
      vernal,
      quarter,
      panorama: 0,
      size: small,
      jitter: [halton(phase, 2) - 0.5, halton(phase, 3) - 0.5],
      displaySize: [width, height],
    };
    this.#frame.set(values);
    for (const [i, face] of FACES.entries()) {
      const [right, up, forward] = face;
      const own = {
        right,
        up,
        forward,
        panorama: 1,
        size: [FACE, FACE],
        jitter: [0, 0],
        displaySize: [FACE, FACE],
        pixelAngle: 2 / FACE,
      };
      this.#frame.set({ ...values, ...own }, this.#faceFrames[i]);
    }
    this.#previous = { eye, basis, exposure };
  }
}
