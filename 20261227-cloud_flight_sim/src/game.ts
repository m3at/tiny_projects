import { type Ambience, FlightSound } from './app/audio.ts';
import { AutoDetail } from './app/auto-detail.ts';
import { CameraRig } from './app/camera.ts';
import type { DesktopInterface } from './app/desktop-ui.ts';
import type { Command, Input } from './app/input.ts';
import { followLoading } from './app/loading.ts';
import { DETAIL_SCALE, HOURS, type Settings, WEATHER } from './app/settings.ts';
import type { Interface, State, Topic } from './app/ui.ts';
import { drawCockpit } from './cockpit/cockpit.ts';
import { GpuUnavailable, report, requestGpu } from './gpu/context.ts';
import { activity } from './gpu/work.ts';
import type { Vec3 } from './linear/vec3.ts';
import * as vec3 from './linear/vec3.ts';
import { clamp, ramp } from './math.ts';
import weights from './model/weights.json';
import { moonDirection, sunDirection } from './render/celestial.ts';
import { craterOf, islandsAround } from './render/islands.ts';
import type { Quality } from './render/quality.ts';
import { Renderer, type Scene, type View } from './render/renderer.ts';
import type { Conditions as Weather } from './render/tempest.ts';
import { SCOOPING } from './sim/afloat.ts';
import { AIRFRAMES, type Airframe } from './sim/airframe.ts';
import { PRESSING, skims } from './sim/assist.ts';
import { type Controls, GRAVITY } from './sim/control.ts';
import {
  type Aircraft,
  bodyAxes,
  createAircraft,
  instruments,
  stepFlight,
  successor,
} from './sim/flight.ts';
import { learnSlope, type Plane } from './sim/hull.ts';

/** Height of the aircraft's centre above whatever it touches, in metres, unless it can land. */
const CLEARANCE = 3;
/** Height at which a flight begins, and those above the surface at which it goes on after a crash. */
const START = { high: 1500, low: 140 };
const AGAIN = { high: 900, low: 180 };
/** Metres under water at which the bottom may already touch a hull. */
const SHALLOW = 4;
/** Tightest turn in g by which assist counts on getting around the land: harder ones cost too much speed. */
const HARDEST = 16;
/** Hours that pass per second while the clock runs. */
const CLOCK_PACE = 0.03;
/** How much rougher the great storm gets than an ordinary cloud. */
const STORM_TURBULENCE = 2;
/** Seconds in which the spray dies down when the hull leaves a wave. */
const SPRAY_FADE = 0.35;
/** Seconds to look at where the aircraft crashed into the sea. */
const SINKING = 1.6;
/** Engine power that reversed propellers look and sound like. */
const REVERSED = 0.35;
/** Seconds that a warning stays, since an aircraft held at the edge of a stall goes in and out of it. */
const WARNING = 1.5;
/** Seconds of flying after which the essential controls fade from view. */
const HINT_SECONDS = 10;
/** Milliseconds after which the flight begins even if some effects are not ready. */
const PATIENCE = 12000;
/** Milliseconds after which a page that was out of sight has noticed all that happened meanwhile. */
const BACK = 3000;
const RETRIED = 'retried';
/** Whether the page has started again with less, which it remembers while its tab is open, where browsers let it. */
function retried(now = false) {
  try {
    if (now) sessionStorage[RETRIED] = true;
    return !!sessionStorage[RETRIED];
  } catch {
    return false;
  }
}

/** What a page adds to the game: how it looks, how it is controlled, and how much it asks of the GPU. */
export type Page = {
  settings: Settings;
  quality: Quality;
  ui: Interface &
    Partial<Pick<DesktopInterface, 'describe' | 'setOnPanel' | 'shiftHour' | 'tellPower'>>;
  input: Pilot;
  /** What to do about a browser without WebGPU. */
  advice: string;
  /** Once all is ready, resolves when the player wants to begin. */
  invite?: () => Promise<void>;
  /** Carries out what concerns nothing but the page and its settings. */
  run?: (command: PageCommand) => void;
};
export type PageCommand = Exclude<Command, 'camera' | 'pause' | 'lost' | 'recentre'>;

/** The hands on the controls. */
type Pilot = Pick<Input, 'controls' | 'look' | 'onCommand' | 'recentre'> &
  Partial<Pick<Input, 'source' | 'zoom' | 'clock' | 'power' | 'onZoom'>> & {
    update(
      dt: number,
      options: Parameters<Input['update']>[1] & { craft: Aircraft; airframe: Airframe },
    ): boolean;
  };

async function start({ settings, quality: usual, ui, input, invite, run }: Page) {
  const { canvas } = ui;

  const device = await requestGpu();
  const loading = followLoading();
  let running = true;
  /** What it was doing, in case it fails. */
  let stage = 'preparing';
  const { lighter } = usual;
  let quality = (retried() && lighter) || usual;
  // Phones take the GPU away from pages that nobody sees, which is no reason to go on with less.
  let shown = Number.NEGATIVE_INFINITY;
  document.addEventListener('visibilitychange', () => {
    shown = performance.now();
    if (!running && !document.hidden) location.reload();
  });
  void device.lost.then(({ message }) => {
    running = false;
    sound.suspend();
    if (document.hidden) return;
    if (performance.now() - shown < BACK) {
      location.reload();
      return;
    }
    if (lighter && !retried() && retried(true)) {
      location.reload();
      return;
    }
    const seconds = (performance.now() / 1000).toFixed(1);
    ui.fail('The graphics device stopped.', undefined, [
      ...[`While ${stage}, after ${seconds} s`, message, `GPU: ${activity()}`, ...report],
    ]);
  });
  const context = canvas.getContext('webgpu') as GPUCanvasContext;
  const format = navigator.gpu.getPreferredCanvasFormat();
  const renderer = new Renderer(device, format, weights, quality);
  loading.follow(() => renderer.progress);
  const sound = new FlightSound();
  sound.enabled = settings.sound === 'on';
  // The next frame wakes it.
  document.addEventListener('visibilitychange', () => document.hidden && sound.suspend());
  const camera = new CameraRig();

  let airframe = AIRFRAMES[settings.aircraft];
  let craft = createAircraft([0, airframe.hull ? START.low : START.high, 0], -0.9, airframe.cruise);
  /** The land or the bottom below. */
  let land: Plane | undefined;
  /** The first image is up, but nothing moves yet. */
  let waiting = false;
  let paused = false;
  let lostController = false;
  let autoDetail = new AutoDetail(DETAIL_SCALE.auto, quality.budget);
  let spin = 0;
  /** Seconds for which the player has flown. */
  let flown = 0;
  /** How deep the hull was in the water a moment ago. It skips from crest to crest, but its spray goes on. */
  let dipped = 0;
  /** Seconds since the hull last touched water or sand, and since the tanks last took some in. */
  let dry = Number.POSITIVE_INFINITY;
  let unfilled = Number.POSITIVE_INFINITY;
  /** The last warning, and the seconds since there was reason for it. */
  let warning: State = 'slow';
  let calm = Number.POSITIVE_INFINITY;
  /** Seconds until the flight goes on after a crash into the sea. */
  let sinking = 0;
  let internal: [number, number] = [0, 0];

  function resize() {
    const scale = settings.detail === 'auto' ? autoDetail.scale : DETAIL_SCALE[settings.detail];
    const at = (density: number): [number, number] => [
      Math.max(Math.round(canvas.clientWidth * density), 2),
      Math.max(Math.round(canvas.clientHeight * density), 2),
    ];
    const { density } = quality;
    const output = at(Math.min(density.screen, devicePixelRatio));
    camera.aspect = output[0] / output[1];
    const coarse = settings.detail === 'auto' && autoDetail.coarse;
    const solid = at(Math.min(coarse ? density.coarse : density.solid, devicePixelRatio));
    internal = at(Math.min(scale, density.scene, devicePixelRatio));
    // Even the same size would clear the image just drawn.
    if (canvas.width !== output[0] || canvas.height !== output[1]) {
      [canvas.width, canvas.height] = output;
    }
    renderer.resize(output, solid, internal);
  }
  resize();
  let resizing = 0;
  const watch = new ResizeObserver(() => {
    clearTimeout(resizing);
    resizing = window.setTimeout(() => {
      resize();
      if (waiting) drawFineStill();
    }, 100);
  });
  // In device pixels, which Safari does not know, it notices a move to a screen of another density as well.
  const inPixels = 'devicePixelContentBoxSize' in ResizeObserverEntry.prototype;
  watch.observe(canvas, { box: inPixels ? 'device-pixel-content-box' : 'content-box' });

  ui.onChange = (changed) => {
    if (changed === 'detail') resize();
    if (changed === 'sound') sound.enabled = settings.sound === 'on';
    if (changed === 'aircraft') {
      const { hull } = airframe;
      craft = successor(craft, airframe, AIRFRAMES[settings.aircraft]);
      airframe = AIRFRAMES[settings.aircraft];
      calm = Number.POSITIVE_INFINITY;
      if (hull) {
        // Spray follows from the hull that threw it up, so it cannot outlast that.
        forgetWater();
        leaveTrail(0);
      }
      if (sinking > 0) {
        sinking = 0;
        flyOn();
      }
      input.controls.throttle = craft.power;
      input.controls.afterburner = false;
    }
  };

  input.onCommand = (command) => {
    switch (command) {
      case 'camera':
        camera.mode = camera.mode === 'chase' ? 'nose' : 'chase';
        ui.setInside(camera.mode === 'nose');
        renderer.cut();
        break;
      case 'pause':
        paused = !paused;
        lostController = false;
        break;
      case 'lost':
        paused = lostController = true;
        break;
      case 'recentre':
        camera.resetZoom();
        input.recentre();
        break;
      default:
        run?.(command);
    }
  };
  const stillness = matchMedia('(prefers-reduced-motion: reduce)');
  input.controls.throttle = craft.power;
  input.onZoom = (factor) => camera.zoomBy(factor);

  function state(): State | undefined {
    if (paused) return lostController ? 'lost' : 'paused';
    if (craft.doors > 0 && craft.tank > 0) return 'dropping';
    // Between two waves they do not fill.
    if (unfilled < 2.5 && craft.tank < 1 && craft.doors === 0) return 'filling';
    return calm < WARNING ? warning : undefined;
  }

  /** Tells once about an aircraft that lands on water, when it matters. */
  const told = new Set<string>();
  function tell(before: { tank: number; doors: number }) {
    if (!airframe.hull) return;
    const about = (topic: Topic) => `${settings.aircraft} ${topic}`;
    const once = (topic: Topic) => {
      // Neither covers what is being said, such as the throttle, nor what is about to be.
      if (input.power || ui.saying || ui.bare || told.has(about(topic))) return;
      told.add(about(topic));
      ui.hint(topic);
    };
    const knowsFull = told.has(about('full'));
    if (craft.settled === 1) {
      told.add(about('landing'));
      const { ground } = renderer.probe;
      const { speed } = instruments(craft);
      if (ground > -0.5) {
        if (speed < 1) once('ashore');
      } else if (!airframe.tank) once('afloat');
      else if (craft.tank === 1) once('full');
      else if (craft.tank === 0 && ground < -SHALLOW && speed < SCOOPING.from) once('afloat');
    } else if (craft.settled === 0) {
      if (craft.tank > 0.1 && craft.position[1] > 25) once('loaded');
      const { pitch, throttle } = input.controls;
      if (throttle < 0.15 && craft.position[1] < 300) told.add(about('landing'));
      // While it skips from wave to wave, filling its tanks, it is fast on purpose.
      const pressing = pitch < 0 && craft.position[1] < PRESSING.height;
      if (pressing && skims(airframe, craft, throttle) && dry > 2 && !state()) once('fast');
      if (flown > HINT_SECONDS && renderer.probe.ground < 0 && pitch >= 0) once('landing');
    }
    if (craft.doors > 0 && before.doors === 0 && craft.tank === 0) ui.hint('empty');
    else if (craft.tank === 1 && before.tank < 1 && knowsFull) ui.say('Tanks full.');
  }

  function scene(view: View): Scene {
    const { coverage, storm, cirrus, wind, tempest } = WEATHER[settings.weather];
    const sun = sunDirection(settings.hour);
    const [x, y, z] = view.position;
    const [px, py, pz] = craft.position;
    const cockpit =
      camera.mode === 'nose' && !ui.bare
        ? drawCockpit(settings.aircraft, craft, view, {
            assist: settings.assist === 'on',
            throttle: input.controls.throttle,
            ground: Math.max(renderer.probe.ground, craft.sea?.height ?? 0),
            aspect: canvas.width / canvas.height,
            sun,
            cloud: renderer.probe.cloud,
            flash: renderer.phenomena.flash,
            flicker: !stillness.matches,
          })
        : undefined;
    ui.setOnPanel?.(!!cockpit && cockpit.display !== 'glass' && cockpit.viewForward[1] < 0.25);
    return {
      sun,
      moon: moonDirection(settings.hour),
      coverage,
      storm,
      cirrus,
      wind,
      tempest,
      inside: camera.mode === 'nose',
      cockpit,
      velocity: craft.velocity,
      agility: Math.min(0.8 * airframe.limits.pull - 1, HARDEST) * GRAVITY,
      aircraft: {
        ...bodyAxes(craft.attitude),
        offset: [px - x, py - y, pz - z],
        spin,
        visible: camera.mode === 'chase',
        model: settings.aircraft,
        afterburner: craft.afterburner,
        controls: { ...craft.surfaces, doors: craft.doors, probes: craft.probes },
        load: craft.load,
        immersion: craft.immersion,
      },
    };
  }

  /** Goes on flying somewhere else. */
  function appear(position: Vec3, heading: number) {
    craft = createAircraft(position, heading, airframe.cruise);
    camera.cut();
    renderer.cut();
    forgetWater();
    calm = Number.POSITIVE_INFINITY;
    land = undefined;
  }

  function forgetWater() {
    renderer.trail.clear();
    dipped = 0;
    dry = unfilled = Number.POSITIVE_INFINITY;
  }

  function meetGround() {
    const { ground } = renderer.probe;
    if (airframe.hull) {
      if (!craft.hit) return;
      ui.say(`Hit the ${craft.hit}. Flying on.`, 2500);
      if (craft.hit === 'ground') flyOn();
      else {
        sinking = SINKING;
        craft.impact = 6;
        craft.immersion = 0;
        craft.position[1] = Math.max(craft.position[1], craft.sea?.height ?? 0);
        craft.velocity[1] = 0;
        craft.flow = craft.doors = craft.power = 0;
        sound.splash(craft.impact);
      }
      return;
    }
    const floor = Math.max(ground, 0) + CLEARANCE;
    if (craft.position[1] > floor) return;
    const { climb, bank, heading } = instruments(craft);
    if (ground > 0 || climb < -14 || Math.abs(bank) > 0.9) {
      const [x, , z] = craft.position;
      appear([x, Math.max(ground, 0) + AGAIN.high, z], heading);
      ui.say(`Hit the ${ground > 0 ? 'ground' : 'water'}. Flying on.`, 2500);
      return;
    }
    // A gentle touch just skims the water.
    craft.position[1] = floor;
    craft.velocity[1] = Math.max(craft.velocity[1], 0);
  }

  /** Goes on above where a hull has crashed. */
  function flyOn() {
    const [x, , z] = craft.position;
    const { heading } = instruments(craft);
    appear([x, Math.max(renderer.probe.ground, 0) + AGAIN.low, z], heading);
  }

  /** The sea stops the aircraft in a burst of spray. */
  function sink(dt: number) {
    craft.position = vec3.addScaled(craft.position, craft.velocity, dt);
    craft.velocity = vec3.scale(craft.velocity, Math.exp(-dt / 0.25));
    craft.impact *= Math.exp(-dt / 0.5);
    // It digs in bit by bit, or its wake would begin with a straight edge.
    dipped = craft.immersion = 0.6 * ramp(0, 0.8, SINKING - sinking) ** 2;
    leaveTrail(dt);
    sinking -= dt;
    if (sinking <= 0) flyOn();
  }

  /** Moves the flight on by `dt` seconds. */
  function advance(dt: number, controls: Controls) {
    if (sinking > 0) {
      sink(dt);
      return;
    }
    const weather = renderer.conditionsAt(craft.position);
    const { sea, ground } = renderer.probe;
    land = ground > -SHALLOW ? learnSlope(land, sea.x, sea.z, ground) : undefined;
    const before = { tank: craft.tank, doors: craft.doors, impact: craft.impact };
    stepFlight(craft, airframe, controls, dt, {
      assist: settings.assist === 'on',
      turbulence: Math.max(renderer.probe.cloud, STORM_TURBULENCE * weather.turbulence),
      updraught: weather.updraught,
      ground: Math.max(ground, 0),
      rise: renderer.probe.rise,
      detour: renderer.probe.detour,
      lower: renderer.probe.lower,
      sea,
      land,
    });
    if (craft.impact > before.impact + 0.05) sound.splash(craft.impact);
    tell(before);
    meetGround();
    dipped = Math.max(craft.immersion, dipped * Math.exp(-dt / SPRAY_FADE) - 1e-4);
    dry = craft.settled === 1 ? 0 : dry + dt;
    unfilled = craft.flow > 0 ? 0 : unfilled + dt;
    calm += dt;
    if (craft.recovering || craft.stalled) {
      warning = craft.recovering ? 'slow' : 'stalling';
      calm = 0;
    }
    leaveTrail(dt);
    spin += dt * (25 + effort(controls) * 60);
  }

  /** Engine power to be seen and heard, which reversed propellers need as well. */
  const effort = ({ brake }: Controls) => Math.max(craft.power, REVERSED * brake * craft.settled);

  function leaveTrail(dt: number) {
    renderer.trail.advance(
      {
        position: craft.position,
        right: bodyAxes(craft.attitude).right,
        load: craft.load,
        speed: vec3.length(craft.velocity),
        afterburner: craft.afterburner,
        jet: settings.aircraft === 'jet',
        tip: renderer.tipOf(settings.aircraft),
        // The probes hang lower than the hull, and throw up water of their own.
        immersion: Math.max(dipped, craft.flow > 0 ? 0.05 * craft.probes : 0),
        // The tanks empty within 2.5 seconds.
        pour: clamp(-craft.flow * 2.5),
        impact: craft.impact,
        scoop: dipped > 0 || craft.flow > 0 ? craft.probes : 0,
      },
      dt,
    );
  }

  function hullSounds() {
    if (paused) return { lapping: 0, rush: 0, gurgle: 0, pour: 0 };
    const wet = clamp(craft.immersion * 4);
    const pace = vec3.length(craft.velocity);
    return {
      lapping: wet * ramp(9, 2, pace),
      rush: wet * ramp(1, 45, pace),
      gurgle: craft.flow > 0 ? craft.probes : 0,
      pour: craft.tank > 0 ? craft.doors : 0,
    };
  }

  /** What there is to hear around the aircraft. */
  function ambience({ wind, rain, hail }: Weather): Ambience {
    const { ground } = renderer.probe;
    const [x, y, z] = craft.position;
    const craters = islandsAround(x, z, 1).map((island) => {
      const crater = craterOf(island);
      if (!crater) return 0;
      return Math.exp(-Math.hypot(x - island.x, y - crater.lake, z - island.z) / 1200);
    });
    return {
      surf: Math.exp(-Math.abs(ground) / 7 - (y - Math.max(ground, 0)) / 120),
      rain: Math.max(rain, hail),
      gale: wind,
      rumble: Math.max(...craters, 0),
      ...hullSounds(),
    };
  }

  /** Sounds of the frame just drawn. */
  function hear(view: View, dt: number, controls: Controls) {
    for (const distance of renderer.phenomena.lightning.heard) sound.thunder(distance);
    sound.voices(renderer.heard, view.right, dt);
    sound.update(
      {
        model: settings.aircraft,
        power: paused ? 0 : effort(controls),
        afterburner: paused ? 0 : craft.afterburner,
        speed: paused ? 0 : instruments(craft).speed,
      },
      ambience(renderer.conditionsAt(craft.position)),
    );
  }

  const draw = (view: View, dt: number, override: Partial<Scene> = {}) =>
    renderer.render(
      view,
      { ...scene(view), ...override },
      context.getCurrentTexture().createView(),
      dt,
    );

  const drawStill = () => draw(camera.update(craft, settings.aircraft, input.look, 0, 0), 0);
  /** A single image is grainy, which shows when it stays for long. This many count alike in the average. */
  const drawFineStill = async () => {
    for (let i = 0; i < 28 && running && waiting; i++) {
      drawStill();
      // All at once, they would keep a slow GPU from drawing anything else for seconds.
      await device.queue.onSubmittedWorkDone();
    }
  };

  const asked = performance.now();
  await renderer.ready;
  const unseen = performance.now() - asked > 1000;
  // Not any earlier: painting a configured canvas without an image makes Firefox wait for the GPU
  // process, which would freeze the page while pipelines compile.
  context.configure({ device, format, alphaMode: 'opaque' });
  waiting = true;
  stage = 'drawing the first image';
  drawStill();
  canvas.classList.add('ready');
  ui.describe?.(input.source ?? 'keyboard', true);
  await new Promise(requestAnimationFrame);
  if (unseen || invite) {
    await drawFineStill();
    canvas.classList.add('still');
  }
  stage = 'compiling';
  let compiled = false;
  const complete = renderer
    .complete()
    .catch(console.error)
    .then(() => {
      compiled = true;
      return loading.finish();
    });
  // Compiling holds up every frame, for seconds when the browser has never seen the shaders, so the world
  // stands still until that is over. The controls count from then on.
  await Promise.race([complete, new Promise((resolve) => setTimeout(resolve, PATIENCE))]);
  if (!running) return;
  /** Fades over from a picture that has long stood still, as it lacks what was compiled since. */
  const reveal = async (change: () => void) => {
    const release = () => {
      canvas.classList.remove('still');
      change();
    };
    if (unseen) await document.startViewTransition(release).ready.catch(() => {});
    else release();
  };
  if (import.meta.env.DEV) {
    const { exposeDevTools } = await import('./app/dev-tools.ts');
    exposeDevTools({
      renderer,
      device,
      draw,
      stop: () => {
        running = false;
      },
      appear,
      settings,
      resolution: () => internal,
      fly(dt, controls, film = (view) => view) {
        advance(dt, controls);
        const { ground } = renderer.probe;
        const view = film(camera.update(craft, settings.aircraft, input.look, ground, dt), craft);
        draw(view, dt);
        hear(view, dt, controls);
        return craft;
      },
      sound,
      begin(changes) {
        airframe = AIRFRAMES[settings.aircraft];
        appear(craft.position, instruments(craft).heading);
        Object.assign(craft, changes);
      },
      camera,
      look: input.look,
    });
  }
  if (invite) {
    // Whoever does not wait for the rest of the shaders may begin without them.
    void complete.then(() => {
      if (running && waiting) void reveal(drawFineStill);
    });
    await invite();
    canvas.classList.remove('still');
    loading.leave();
  } else {
    await reveal(loading.leave);
  }
  if (!running) return;
  waiting = false;
  input.recentre();
  let last = performance.now();
  let frameMs = 16.7;
  let view: View | undefined;
  function tick(now: number) {
    if (!running) return;
    requestAnimationFrame(tick);
    if (now - last < quality.pause) return;
    // Long gaps, such as a hidden tab, pause the world instead of jumping ahead.
    const sinceLast = Math.max(now - last, 0) / 1000;
    const elapsed = Math.min(sinceLast, 0.05);
    frameMs += (sinceLast * 1000 - frameMs) * 0.05;
    last = now;
    const dt = paused ? 0 : elapsed;

    const steering = input.update(elapsed, {
      flying: !paused,
      menu: ui.panelOpen,
      hasAfterburner: airframe.afterburner > 0,
      loaded: craft.tank > 0,
      craft,
      airframe,
    });
    if (input.clock) ui.shiftHour?.(input.clock * elapsed * 2);
    if (input.zoom) camera.zoomBy(Math.exp(input.zoom * elapsed));
    if (dt > 0) {
      if (steering) {
        // Clicks and letters count as permission to make sound. Controllers do not, and neither do
        // arrows and Shift in Firefox.
        if (flown === 0 && sound.enabled && !navigator.userActivation.hasBeenActive) {
          ui.hint('silent');
        }
        flown += dt;
      }
      advance(dt, input.controls);
      if (input.power && !state()) ui.tellPower?.(input.controls, airframe, dry < 2);
      if (settings.clock === 'running') {
        settings.hour = (settings.hour + dt * CLOCK_PACE) % HOURS.max;
      }
    }
    // A crash is watched from where the camera was.
    if (sinking <= 0 || !view) {
      view = camera.update(craft, settings.aircraft, input.look, renderer.probe.ground, elapsed);
    }
    draw(view, dt);
    hear(view, dt, input.controls);
    // Until then, compiling delays frames at any resolution.
    if (compiled && settings.detail === 'auto') {
      const highest = Math.min(quality.density.scene, devicePixelRatio);
      if (autoDetail.update(sinceLast, renderer.recorder.total(), highest)) resize();
      if (autoDetail.exhausted && lighter && quality !== lighter) {
        quality = lighter;
        autoDetail = new AutoDetail(DETAIL_SCALE.auto, quality.budget);
        resize();
      }
    }

    const { speed, altitude } = instruments(craft);
    ui.status(state(), craft.tank);
    ui.describe?.(input.source ?? 'keyboard', flown < HINT_SECONDS);
    ui.update(
      { speed, altitude },
      `${Math.round(1000 / frameMs)} fps, GPU ${renderer.recorder.total().toFixed(1)} ms, ${internal.join(' × ')}`,
      { craft, controls: input.controls },
    );
  }

  stage = 'flying';
  requestAnimationFrame(tick);
}

/** Runs the game in a page until that is closed. */
export const launch = (page: Page) =>
  start(page).catch((error: Error) => {
    console.error(error);
    if (error instanceof GpuUnavailable) {
      const advice = navigator.gpu ? 'This browser has none for this graphics chip.' : page.advice;
      page.ui.fail('Cloud Flight needs WebGPU.', advice);
    } else page.ui.fail('Cloud Flight could not start.', undefined, [String(error), ...report]);
  });
