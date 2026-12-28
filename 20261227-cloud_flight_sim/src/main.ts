import { type Ambience, FlightSound } from './app/audio.ts';
import { AutoDetail } from './app/auto-detail.ts';
import { CameraRig } from './app/camera.ts';
import { type Command, Input } from './app/input.ts';
import { DETAIL_SCALE, HOURS, parseSettings, WEATHER } from './app/settings.ts';
import { Interface } from './app/ui.ts';
import { drawCockpit } from './cockpit/cockpit.ts';
import { GpuUnavailable, requestGpu } from './gpu/context.ts';
import type { Vec3 } from './linear/vec3.ts';
import * as vec3 from './linear/vec3.ts';
import { clamp, ramp } from './math.ts';
import weights from './model/weights.json';
import { moonDirection, sunDirection } from './render/celestial.ts';
import { craterOf, islandsAround } from './render/islands.ts';
import { Renderer, type Scene, type View } from './render/renderer.ts';
import type { Conditions as Weather } from './render/tempest.ts';
import { SCOOPING } from './sim/afloat.ts';
import { AIRFRAMES, MODELS } from './sim/airframe.ts';
import { PRESSING } from './sim/assist.ts';
import { type Controls, GRAVITY } from './sim/control.ts';
import { bodyAxes, createAircraft, instruments, stepFlight, successor } from './sim/flight.ts';
import { learnSlope, type Plane } from './sim/hull.ts';

/** Pixels per CSS pixel for aircraft and trees when time is short. */
const COARSE_DENSITY = 1.4;
/** Height of the aircraft's centre above whatever it touches, in metres, unless it can land. */
const CLEARANCE = 3;
/** Height at which a flight begins, and those above the surface at which it goes on after a crash. */
const START = { high: 1500, low: 140 };
const AGAIN = { high: 900, low: 180 };
/** Metres under water at which the bottom may already touch a hull. */
const SHALLOW = 4;
/** Hours that pass per second while the clock runs. */
const CLOCK_PACE = 0.03;
/** How much rougher the great storm gets than an ordinary cloud. */
const STORM_TURBULENCE = 2;
/** Seconds in which the spray dies down when the hull leaves a wave. */
const SPRAY_FADE = 0.35;
/** Seconds to look at where the aircraft crashed into the sea. */
const SINKING = 1.6;
/** Seconds of flying after which the essential controls fade from view. */
const HINT_SECONDS = 10;
/** Milliseconds after which the flight begins even if some effects are not ready. */
const PATIENCE = 12000;

const settings = parseSettings(location.search);
const ui = new Interface(settings);

async function start() {
  const { canvas } = ui;

  const device = await requestGpu();
  let running = true;
  void device.lost.then(() => {
    running = false;
    sound.suspend();
    ui.fail('The graphics device stopped. Reload to continue.');
  });
  const context = canvas.getContext('webgpu') as GPUCanvasContext;
  const format = navigator.gpu.getPreferredCanvasFormat();
  const renderer = new Renderer(device, format, weights);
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
  const autoDetail = new AutoDetail(DETAIL_SCALE.auto);
  let spin = 0;
  /** How deep the hull was in the water a moment ago. It skips from crest to crest, but its spray goes on. */
  let dipped = 0;
  /** Seconds since the hull last touched water, and since the tanks last took some in. */
  let dry = Number.POSITIVE_INFINITY;
  let unfilled = Number.POSITIVE_INFINITY;
  /** Seconds until the flight goes on after a crash into the sea. */
  let sinking = 0;
  let internal: [number, number] = [0, 0];

  function resize() {
    const scale = settings.detail === 'auto' ? autoDetail.scale : DETAIL_SCALE[settings.detail];
    const at = (density: number): [number, number] => [
      Math.max(Math.round(canvas.clientWidth * density), 2),
      Math.max(Math.round(canvas.clientHeight * density), 2),
    ];
    const output = at(devicePixelRatio);
    camera.aspect = output[0] / output[1];
    const coarse = settings.detail === 'auto' && autoDetail.coarse;
    const solid = at(coarse ? Math.min(COARSE_DENSITY, devicePixelRatio) : devicePixelRatio);
    internal = at(Math.min(scale, devicePixelRatio));
    // Even the same size would clear the image just drawn.
    if (canvas.width !== output[0] || canvas.height !== output[1]) {
      [canvas.width, canvas.height] = output;
    }
    renderer.resize(output, solid, internal);
  }
  resize();
  let resizing = 0;
  new ResizeObserver(() => {
    clearTimeout(resizing);
    resizing = window.setTimeout(() => {
      resize();
      if (waiting) drawStill();
    }, 100);
    // Fires as well when the window moves to a screen of another density.
  }).observe(canvas, { box: 'device-pixel-content-box' });

  ui.onChange = (changed) => {
    if (changed === 'detail') resize();
    if (changed === 'sound') sound.enabled = settings.sound === 'on';
    if (changed === 'aircraft') {
      const { hull } = airframe;
      craft = successor(craft, airframe, AIRFRAMES[settings.aircraft]);
      airframe = AIRFRAMES[settings.aircraft];
      if (hull) {
        // Spray follows from the hull that threw it up, so it cannot outlast that.
        forgetWater();
        leaveTrail(0);
      }
      input.controls.throttle = craft.power;
      input.controls.afterburner = false;
    }
  };

  function run(command: Command) {
    switch (command) {
      case 'camera':
        camera.mode = camera.mode === 'chase' ? 'nose' : 'chase';
        ui.setInside(camera.mode === 'nose');
        renderer.cut();
        break;
      case 'aircraft':
        ui.choose(
          'aircraft',
          MODELS[(MODELS.indexOf(settings.aircraft) + 1) % MODELS.length] ?? 'propeller',
        );
        break;
      case 'assist':
        ui.choose('assist', settings.assist === 'on' ? 'off' : 'on');
        break;
      case 'pause':
        paused = !paused;
        lostController = false;
        break;
      case 'hide':
        ui.toggleBare();
        break;
      case 'panel':
        ui.togglePanel();
        if (ui.panelOpen && input.source === 'gamepad') ui.focusFirstRow();
        break;
      case 'close':
        ui.togglePanel(false);
        break;
      case 'recentre':
        camera.resetZoom();
        input.recentre();
        break;
      default:
        ui.choose('weather', command);
    }
  }
  const stillness = matchMedia('(prefers-reduced-motion: reduce)');
  const input = new Input(canvas);
  input.controls.throttle = craft.power;
  input.onCommand = run;
  input.onZoom = (factor) => camera.zoomBy(factor);
  input.onButton = (button) => ui.navigate(button);
  input.onConnection = (state) => {
    if (state === 'lost') paused = lostController = true;
    if (state === 'unknown') ui.say('Controller not recognised. Keys still work.', 5000);
  };

  function status() {
    if (paused) {
      const resume = `Paused. ${input.source === 'gamepad' ? 'View' : 'P'} to resume.`;
      return lostController ? `Controller lost. ${resume}` : resume;
    }
    if (craft.doors > 0 && craft.tank > 0) return `Dropping, ${tankLevel()} left`;
    // Between two waves they do not fill.
    if (unfilled < 2.5 && craft.tank < 1 && craft.doors === 0)
      return `Filling the tanks, ${tankLevel()}`;
    if (craft.recovering) return 'Too slow. Assist is recovering.';
    return craft.stalled ? 'Stalling. Let go of the stick.' : '';
  }

  const tankLevel = () => `${Math.round(craft.tank * 10) * 10}%`;

  /** What to tell once about an aircraft that lands on water, when it matters. */
  const told = new Set<string>();
  function tell(before: { tank: number; doors: number }) {
    if (!airframe.hull) return;
    const pad = input.source === 'gamepad';
    const about = (topic: 'landing' | 'fast' | 'afloat' | 'full' | 'loaded' | 'ashore') =>
      `${settings.aircraft} ${topic}`;
    const once = (topic: Parameters<typeof about>[0], text: string) => {
      // Neither covers what is being said, such as the throttle, nor what is about to be.
      if (input.power || ui.saying || told.has(about(topic))) return;
      told.add(about(topic));
      ui.say(text, 6000);
    };
    const knowsFull = told.has(about('full'));
    const takeOff = pad
      ? 'Hold RB and pull the stick to take off.'
      : 'Hold Shift and S to take off.';
    const down = pad ? 'Push the stick' : 'Hold W';
    const drop = pad ? 'Keep the left stick pressed' : 'Hold G';
    const slower = `Hold ${pad ? 'LB' : 'Space'} to`;
    if (craft.settled === 1) {
      told.add(about('landing'));
      const { ground } = renderer.probe;
      if (ground > -0.5) once('ashore', `${slower} back off the beach.`);
      else if (!airframe.tank) once('afloat', takeOff);
      else if (craft.tank === 1) once('full', `Tanks full. ${takeOff}`);
      else if (craft.tank === 0 && ground < -SHALLOW && instruments(craft).speed < SCOOPING.from) {
        once('afloat', `Hold ${pad ? 'RB and push the stick' : 'Shift and W'} to fill the tanks.`);
      }
    } else if (craft.settled === 0) {
      if (craft.tank > 0.1 && craft.position[1] > 25) once('loaded', `${drop} to drop the water.`);
      const { pitch, throttle } = input.controls;
      if (throttle < 0.15 && craft.position[1] < 300) told.add(about('landing'));
      const low = craft.position[1] < PRESSING.height;
      // While it skips from wave to wave, filling its tanks, it is fast on purpose.
      if (low && pitch < 0 && throttle >= PRESSING.power && !status()) {
        once('fast', `Too much power to land. ${slower} slow down.`);
      }
      if (flown > HINT_SECONDS && renderer.probe.ground < 0) {
        // Without assist, nothing would end that dive.
        const skim = settings.assist === 'on' ? `${down} down to` : 'Slow down and skim';
        once(
          'landing',
          `${skim} the water ${airframe.tank ? 'until the tanks are full' : 'to land'}.`,
        );
      }
    }
    if (craft.doors > 0 && before.doors === 0 && craft.tank === 0) {
      ui.say('The tanks are empty. Skim the water to fill them.', 4000);
    } else if (craft.tank === 1 && before.tank < 1 && knowsFull) ui.say('Tanks full.');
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
    ui.setOnPanel(!!cockpit && cockpit.display !== 'glass' && cockpit.viewForward[1] < 0.25);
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
      agility: (0.8 * airframe.limits.pull - 1) * GRAVITY,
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
      sea,
      land,
    });
    if (craft.impact > before.impact + 0.05) sound.splash(craft.impact);
    tell(before);
    meetGround();
    dipped = Math.max(craft.immersion, dipped * Math.exp(-dt / SPRAY_FADE) - 1e-4);
    dry = craft.immersion > 0 ? 0 : dry + dt;
    unfilled = craft.flow > 0 ? 0 : unfilled + dt;
    leaveTrail(dt);
    spin += dt * (25 + craft.power * 60);
  }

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

  const draw = (view: View, dt: number, override: Partial<Scene> = {}) =>
    renderer.render(
      view,
      { ...scene(view), ...override },
      context.getCurrentTexture().createView(),
      dt,
    );

  const drawStill = () => draw(camera.update(craft, settings.aircraft, input.look, 0, 0), 0);

  const asked = performance.now();
  await renderer.ready;
  const unseen = performance.now() - asked > 1000;
  // Not any earlier: painting a configured canvas without an image makes Firefox wait for the GPU
  // process, which would freeze the page while pipelines compile.
  context.configure({ device, format, alphaMode: 'opaque' });
  waiting = true;
  drawStill();
  canvas.classList.add('ready');
  ui.describe(input.source, true);
  await new Promise(requestAnimationFrame);
  // A single image is grainy, which shows when it stays for long. This many count alike in the average.
  if (unseen) {
    for (let i = 1; i < 28; i++) drawStill();
    canvas.classList.add('still');
  }
  setTimeout(() => waiting && running && ui.status('Almost ready'), 700);
  let compiled = false;
  const complete = renderer
    .complete()
    .catch(console.error)
    .then(() => {
      compiled = true;
    });
  // Compiling holds up every frame, for seconds when the browser has never seen the shaders, so the world
  // stands still until that is over. The controls count from then on.
  await Promise.race([complete, new Promise((resolve) => setTimeout(resolve, PATIENCE))]);
  if (!running) return;
  waiting = false;
  ui.status('');
  // Fades over from a picture that has long stood still, as it lacks what was compiled since.
  const release = () => canvas.classList.remove('still');
  if (unseen) await document.startViewTransition(release).ready.catch(() => {});
  input.recentre();
  let last = performance.now();
  let frameMs = 16.7;
  let flown = 0;
  let view: View | undefined;
  function tick(now: number) {
    if (!running) return;
    requestAnimationFrame(tick);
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
    });
    if (input.clock) ui.shiftHour(input.clock * elapsed * 2);
    camera.zoomBy(Math.exp(input.zoom * elapsed));
    const weather = renderer.conditionsAt(craft.position);
    if (dt > 0) {
      if (steering) {
        // Clicks and letters count as permission to make sound. Controllers do not, and neither do
        // arrows and Shift in Firefox.
        if (flown === 0 && sound.enabled && !navigator.userActivation.hasBeenActive) {
          ui.say('Click or press a letter key for sound.', 5000);
        }
        flown += dt;
      }
      advance(dt, input.controls);
      if (input.power && !status()) sayPower();
      if (settings.clock === 'running') {
        settings.hour = (settings.hour + dt * CLOCK_PACE) % HOURS.max;
      }
    }
    // A crash is watched from where the camera was.
    if (sinking <= 0 || !view) {
      view = camera.update(craft, settings.aircraft, input.look, renderer.probe.ground, elapsed);
    }
    draw(view, dt);
    for (const distance of renderer.phenomena.lightning.heard) sound.thunder(distance);
    sound.voices(renderer.heard, view.right, dt);
    // Until then, compiling delays frames at any resolution.
    if (compiled && settings.detail === 'auto') {
      if (autoDetail.update(sinceLast, renderer.recorder.total(), devicePixelRatio)) resize();
    }

    const { speed, altitude } = instruments(craft);
    sound.update(
      {
        model: settings.aircraft,
        power: paused ? 0 : craft.power,
        afterburner: paused ? 0 : craft.afterburner,
        speed: paused ? 0 : speed,
      },
      ambience(weather),
    );
    ui.status(status());
    ui.describe(input.source, flown < HINT_SECONDS);
    ui.update(
      { speed, altitude },
      `${Math.round(1000 / frameMs)} fps, GPU ${renderer.recorder.total().toFixed(1)} ms, ${internal.join(' × ')}`,
    );
  }

  function sayPower() {
    const { throttle, afterburner, brake } = input.controls;
    const twice = input.source === 'gamepad' ? 'RB twice' : 'Shift twice';
    if (brake > 0.1) ui.say(dry < 2 ? 'Reverse' : 'Airbrake');
    else if (afterburner) ui.say('Afterburner');
    else if (throttle === 1 && airframe.afterburner)
      ui.say(`Full power. ${twice} for afterburner.`);
    else ui.say(`${Math.round(throttle * 100)}% power`);
  }
  requestAnimationFrame(tick);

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
      fly(dt, controls) {
        advance(dt, controls);
        draw(camera.update(craft, settings.aircraft, input.look, renderer.probe.ground, dt), dt);
        return craft;
      },
      begin(changes) {
        airframe = AIRFRAMES[settings.aircraft];
        appear(craft.position, instruments(craft).heading);
        Object.assign(craft, changes);
      },
      camera,
      look: input.look,
    });
  }
}

start().catch((error: Error) => {
  console.error(error);
  ui.fail(
    error instanceof GpuUnavailable
      ? 'Cloud Flight needs WebGPU.\nUpdate your browser, then reload.'
      : 'Cloud Flight could not start.\nReload to try again.',
  );
});
