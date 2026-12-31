import { Uniform } from '../gpu/layout.ts';
import { createMemory } from '../gpu/memory.ts';
import type { Resources } from '../gpu/pass.ts';
import type { Recorder } from '../gpu/recorder.ts';
import type { Vec3 } from '../linear/vec3.ts';
import { clamp, smoothstep } from '../math.ts';
import { EARTH_RADIUS, GEO_ALTITUDE } from '../sim/earth.ts';
import type { World } from '../world.ts';
import { FLEET, fleetCourses, fleetLamps, type Sailing, sailing } from './fleet.ts';
import { portLamps, WARM } from './lamps.ts';
import light from './light.wgsl?raw';
import { drawBatches, loadStock, type Stock } from './meshes.ts';
import { createNoiseMap } from './noise.ts';
import { CRADLE_SHIP, PASSERS, passers, shipAt } from './passing.ts';
import { HINGES, type PetalMesh, petalIndices, petalShapes } from './petals.ts';
import { createPipelines, SHADOW_FORMAT } from './pipelines.ts';
import { aboveSea, lens, onRibbon, Placer } from './placer.ts';
import { COUNTERWEIGHT, CRADLE, THING, THINGS } from './places.ts';
import {
  breath,
  placeClimber,
  placeCradle,
  placeEnd,
  placeFreighter,
  placePort,
  placeStation,
  ringAngle,
} from './scenery.ts';
import { ShadowView } from './shadows.ts';

/** Radius of a driven drum in metres. */
const DRUM = 0.4615;
/** Strips that sea.wgsl draws for foam along walls and for streaks of lamps, and vertices of each. */
const FOAM = { strips: 3, vertices: (128 + 1) * 2 };
const STREAK_VERTICES = (10 + 1) * 2;
/** Height of the sun above which the lamps of the port leave no streaks on the sea. */
const STREAKS_BELOW = 0.12;
/** Metres after which all patterns of ribbon.wgsl repeat. */
const MARKS = 6400;
const RIBBON_VERTICES = (72 * 2 + 1) * 2;
/** Distances in metres up to which things are drawn. */
const SEEN = { climber: 50e3, flower: 200e3, port: 120e3, station: 400e3, small: 60e3 };
/** The flower on top of the station: where its hinges are, and how much larger it is than that of a climber. */
const CROWN = { height: 112.6, scale: 1.9 };
/** Metres below the station between which the petals of an arriving climber fold. */
const FOLDING = { from: 1050, to: 150 };

/** Heights of things, or none for the climber, and about how large they are, in metres. */
const SIZES = [
  [undefined, 60],
  [0, 400],
  [CRADLE, 60],
  [GEO_ALTITUDE, 250],
  [COUNTERWEIGHT, 60],
] as const;
/** Pixels that a thing has to measure for its shadows to matter. */
const SHADOWS_FROM = 90;

/** What decides on shadows apart from the light, or nothing where the pendulum swings. */
function stillness(world: World, near: { station: boolean; cradle: boolean }, open: number) {
  if (world.inside) return '';
  const { time, sun, petals } = world;
  // The ring moves by less than two pixels of its map in each of these steps.
  const ring = near.station ? Math.round(ringAngle(time) / 0.003) : 0;
  const ship = near.cradle ? shipAt(time) : { at: [0, 0, 0], open: 0 };
  const moved = ship.at.map((x) => (x as number).toFixed(1));
  // Petals follow the sun slowly.
  return [
    open.toFixed(3),
    petals > 0,
    ring,
    moved,
    ship.open.toFixed(2),
    sun.map((x) => x.toFixed(3)),
  ].join();
}

/** Eight petals: their part of `Scene` in light.wgsl, where the hinges are and how far they reach, and whether they cast shadows. */
type Flower = { values: Parameters<Uniform['set']>[0]; at: Vec3; size: number; casts: boolean };
/** Metres within which petals take all triangles. */
const FINE_PETALS = 90;

/** All that is built: climbers, ribbon, port and station. */
export class Things {
  readonly #device: GPUDevice;
  readonly #pipelines;
  readonly #scene: Uniform;
  /** Of each flower, for the image and for the two shadow maps. The first is that of the climber, and for all else. */
  readonly #scenes: { image: GPUBufferBinding; maps: [GPUBufferBinding, GPUBufferBinding] }[];
  readonly #own: Resources;
  readonly #portLamps: number;
  readonly #petals: { indices: GPUBuffer; levels: { fine: PetalMesh; coarse: PetalMesh } };
  readonly #shadowLayers: GPUTextureView[];
  readonly #placer = new Placer();
  readonly #shadows: ShadowView;
  readonly #buffers;
  #stock?: Stock;
  #flowers: Flower[] = [];
  #portInView = false;
  #boats: Sailing[] = [];
  /** The day of the last image, and the seconds that boats sailed on since the days stand still. */
  #sailed = { days: 0, on: 0 };
  /** How far the drums have turned, in radians. */
  #rolled = 0;

  /** `small` takes a quarter of the memory for shadows, for phones. */
  constructor(device: GPUDevice, { small = false } = {}) {
    this.#device = device;
    this.#shadows = new ShadowView(small ? 1024 : 2048);
    this.#pipelines = createPipelines(device);
    this.#scene = new Uniform(device, light, 'Scene');
    const another = () => this.#scene.another();
    this.#scenes = Array.from({ length: 4 }, () => ({
      image: another(),
      maps: [another(), another()],
    }));
    const { STORAGE, INDEX } = GPUBufferUsage;
    const lamps = portLamps();
    this.#portLamps = lamps.length / 8;
    this.#buffers = {
      objects: createMemory(device, this.#placer.data.byteLength, STORAGE),
      thingPlaces: createMemory(device, THINGS * 16, STORAGE),
      thingLight: createMemory(device, 4 * THINGS * 16, STORAGE),
      sparkList: createMemory(device, PASSERS * 16, STORAGE),
      lampList: createMemory(device, lamps.byteLength + FLEET.length * 32, STORAGE),
      boatList: createMemory(device, FLEET.length * 16, STORAGE),
    };
    device.queue.writeBuffer(this.#buffers.lampList.buffer, 0, lamps);
    const { indices, levels } = petalIndices();
    this.#petals = { indices: createMemory(device, indices.byteLength, INDEX).buffer, levels };
    device.queue.writeBuffer(this.#petals.indices, 0, indices);

    const shadow = device.createTexture({
      size: [this.#shadows.size, this.#shadows.size, 2],
      format: SHADOW_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.#shadowLayers = [0, 1].map((baseArrayLayer) =>
      shadow.createView({ dimension: '2d', baseArrayLayer, arrayLayerCount: 1 }),
    );
    this.#own = {
      ...this.#buffers,
      sunShadow: shadow.createView(),
      shadowSampler: device.createSampler({
        compare: 'greater-equal',
        magFilter: 'linear',
        minFilter: 'linear',
      }),
      noiseMap: createNoiseMap(device),
    };
  }

  async load() {
    this.#stock = await loadStock(this.#device);
  }

  /** Shadow maps and animation. `shared` has the uniform `frame`, the samplers, the tables of the air and `panoramaMap`. */
  prepare(recorder: Recorder, world: World, shared: Resources) {
    if (!this.#stock) return;
    const { view, climber, freight } = world;
    const { eye } = view;
    const away = (height: number) => Math.hypot(...onRibbon(view, height));
    this.#rolled = (this.#rolled + (world.climbSpeed / DRUM) * world.dt) % (2 * Math.PI);

    // The sun may still shine on a climber far above a camera in the dark.
    const height = Math.max(eye[1], away(climber) < 1e6 ? climber : 0);
    const dip = -Math.sqrt(height * (2 * EARTH_RADIUS + height)) / (EARTH_RADIUS + height);
    const moonlit = world.sun[1] < dip - 0.018;
    const near = {
      climber: away(climber) < SEEN.climber,
      port: away(0) < SEEN.port && aboveSea(view) > 0,
      station: away(GEO_ALTITUDE) < SEEN.station,
      cradle: away(CRADLE) < SEEN.small,
      end: away(COUNTERWEIGHT) < SEEN.small,
    };
    this.#portInView = near.port;
    const { days, dt, cut } = world;
    const { on } = this.#sailed;
    this.#sailed = { days, on: cut ? 0 : days === this.#sailed.days ? on + dt : on };
    this.#boats = near.port ? sailing(days * 86400 + this.#sailed.on) : [];
    const folding = (GEO_ALTITUDE - climber - FOLDING.to) / (FOLDING.from - FOLDING.to);
    const open = Math.min(world.petals, clamp(folding, 0, 1));
    const light = moonlit ? world.moon : world.sun;
    const largest = Math.max(...SIZES.map(([height, size]) => size / away(height ?? climber)));
    const aspect = innerWidth / innerHeight;
    const pixels = (largest * innerHeight) / (2 * lens(view.fov, aspect));
    if (light[1] < dip - 0.018 || pixels < SHADOWS_FROM) {
      this.#shadows.none(light);
    } else {
      this.#shadows.update(world, light, stillness(world, near, open));
    }

    this.#place(world, near);
    this.#flowers = this.#flowersOf(world, near, open, dip);
    this.#writeScenes(world, moonlit);
    const { queue } = this.#device;
    const { objects, thingPlaces, thingLight, sparkList, lampList, boatList } = this.#buffers;
    queue.writeBuffer(objects.buffer, 0, this.#placer.data, 0, this.#placer.used);
    if (near.port) {
      queue.writeBuffer(lampList.buffer, this.#portLamps * 32, fleetLamps(this.#boats, WARM));
      queue.writeBuffer(boatList.buffer, 0, fleetCourses(this.#boats));
    }
    // Satellites glint in the sun only.
    queue.writeBuffer(sparkList.buffer, 0, passers(world.time, moonlit ? 0 : eye[1]));
    const places = new Float32Array(THINGS * 4);
    for (const [thing, at] of [
      [THING.climber, climber + 5],
      [THING.freight, freight ?? climber],
      [THING.port, 12],
      [THING.station, GEO_ALTITUDE + 20],
      [THING.cradle, CRADLE],
      [THING.end, COUNTERWEIGHT],
    ] as const) {
      places.set(onRibbon(view, at), thing * 4);
    }
    queue.writeBuffer(thingPlaces.buffer, 0, places);

    const own = this.#resources(shared);
    const pass = recorder.compute('thing light');
    this.#pipelines.light.dispatch(pass, { ...own, thingLightOut: thingLight }, 1);
    pass.end();
    this.#castShadows(recorder, own, this.#stock);
  }

  #place(world: World, near: Record<'climber' | 'port' | 'station' | 'cradle' | 'end', boolean>) {
    const placer = this.#placer;
    const { meshes } = this.#stock as Stock;
    placer.begin(world.view, innerWidth / innerHeight, this.#shadows);
    if (near.climber) placeClimber(placer, meshes, world, this.#rolled);
    if (world.freight !== undefined) placeFreighter(placer, meshes, world, world.freight);
    if (near.port) placePort(placer, meshes, world, this.#boats);
    if (near.station) placeStation(placer, meshes, world);
    if (near.cradle) placeCradle(placer, meshes, world);
    if (near.end) placeEnd(placer, meshes, world);
  }

  #flowersOf(world: World, near: { station: boolean; cradle: boolean }, open: number, dip: number) {
    const { view, climber, freight, sun, time } = world;
    /** `height` is that of the hinges. */
    const add = (height: number, x: number, scale: number, thing: number, opened: number) => {
      const [ax, ay, az] = onRibbon(view, height);
      const at = [ax + x, ay - HINGES * scale, az];
      const petals = petalShapes(opened, sun, dip);
      flowers.push({
        values: { flower: at, flowerScale: scale, flowerThing: thing, petals },
        at: [ax + x, ay, az],
        size: 64 * scale,
        casts: thing === THING.climber || thing === THING.station,
      });
    };
    const flowers: Flower[] = [];
    add(climber + HINGES, 0, 1, THING.climber, open);
    if (near.station) add(GEO_ALTITUDE + CROWN.height, 0, CROWN.scale, THING.station, 1);
    if (freight !== undefined) add(freight + HINGES, 0, 1, THING.freight, world.petals);
    if (near.cradle) {
      const { at, open: opened } = shipAt(time);
      const { hinges, scale } = CRADLE_SHIP;
      if (opened > 0) add(CRADLE + at[1] + hinges, at[0], scale, THING.cradle, opened);
    }
    return flowers;
  }

  #writeScenes(world: World, moonlit: boolean) {
    const { view, climber, inside, sun } = world;
    const { eye } = view;
    const shadows = this.#shadows;
    const at = onRibbon(view, climber);
    const values = {
      light: shadows.light,
      moonlit: Number(moonlit),
      shadowRight: shadows.right,
      shadowUp: shadows.up,
      shadowSquares: shadows.squares.map(({ centre, half }) => [...centre, half]),
      lamps: world.lamps,
      climber: at,
      inside: Number(inside),
      height: ((eye[1] % MARKS) + MARKS) % MARKS,
      passing: inside || Math.hypot(...at) < 300 ? world.climbSpeed : 0,
      ribbonFrom: -eye[1],
      ribbonTo: COUNTERWEIGHT - eye[1],
      breath: breath(world),
      docking: smoothstep(-260, -90, climber - GEO_ALTITUDE),
      // Dimmed by day, but not off.
      portLamps: 0.2 + 0.8 * clamp((0.14 - sun[1]) / 0.18, 0, 1),
    };
    for (const [i, flower] of this.#flowers.entries()) {
      const scenes = this.#scenes[i];
      if (!scenes) break;
      this.#scene.set({ ...values, ...flower.values }, scenes.image);
      if (!flower.casts) continue;
      for (const [map, scene] of scenes.maps.entries()) {
        this.#scene.set({ ...values, ...flower.values, casting: map }, scene);
      }
    }
  }

  #castShadows(recorder: Recorder, own: Resources, stock: Stock) {
    for (const map of [0, 1] as const) {
      if (!this.#shadows.stale[map]) continue;
      const pass = recorder.render('shadow', {
        colorAttachments: [],
        depthStencilAttachment: {
          view: this.#shadowLayers[map] as GPUTextureView,
          depthClearValue: 0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      const { solidShadow, petalShadow } = this.#pipelines;
      const batches = this.#placer.batches.shadows[map];
      for (const [i, { at, size, casts }] of this.#flowers.entries()) {
        const scene = this.#scenes[i]?.maps[map];
        if (!casts || !scene) continue;
        if (i === 0 && batches.length) {
          solidShadow.bind(pass, { ...own, scene });
          drawBatches(pass, stock, batches);
        }
        if (!this.#shadows.reaches(map, at, size)) continue;
        petalShadow.bind(pass, { ...own, scene });
        const { first, film, bars } = this.#petals.levels.coarse;
        pass.setIndexBuffer(this.#petals.indices, 'uint32');
        pass.drawIndexed(film + bars, 8, first);
      }
      pass.end();
    }
  }

  /** Into rgba16float with `SAMPLES` samples and depth32float, over the backdrop. */
  draw(pass: GPURenderPassEncoder, world: World, shared: Resources) {
    const stock = this.#stock;
    if (!stock) return;
    const own = this.#resources(shared);
    const p = this.#pipelines;
    const { solid, image, glass } = this.#placer.batches;
    p.solid.bind(pass, own);
    drawBatches(pass, stock, solid);
    if (image.length) {
      p.mirrored.bind(pass, own);
      drawBatches(pass, stock, image);
    }
    if (this.#portInView) {
      const lamps = this.#portLamps + FLEET.length;
      p.sea.bind(pass, own);
      pass.draw(FOAM.vertices, FOAM.strips);
      if (world.sun[1] < STREAKS_BELOW) {
        pass.draw(STREAK_VERTICES, lamps, 0, FOAM.strips);
      }
      pass.draw(STREAK_VERTICES, 2 * FLEET.length, 0, FOAM.strips + lamps);
    }
    p.ribbon.bind(pass, own);
    pass.draw(RIBBON_VERTICES);
    for (const [i, { at }] of this.#flowers.entries()) {
      const distance = Math.hypot(...at);
      const scene = this.#scenes[i]?.image;
      if (!scene || distance > SEEN.flower) continue;
      const { indices, levels } = this.#petals;
      const { first, film, bars } = distance < FINE_PETALS ? levels.fine : levels.coarse;
      p.film.bind(pass, { ...own, scene });
      pass.setIndexBuffer(indices, 'uint32');
      pass.drawIndexed(film, 8, first);
      p.bars.bind(pass, { ...own, scene });
      pass.drawIndexed(bars, 8, first + film);
    }
    p.sparks.bind(pass, own);
    pass.draw(4, PASSERS);
    if (glass.length) {
      p.glass.bind(pass, own);
      drawBatches(pass, stock, glass);
    }
  }

  #resources(shared: Resources): Resources {
    return { ...shared, ...this.#own, scene: this.#scenes[0]?.image as GPUBufferBinding };
  }
}
