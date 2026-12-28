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
import weights from './model/weights.json';
import { moonDirection, sunDirection } from './render/celestial.ts';
import { craterOf, islandsAround } from './render/islands.ts';
import { Renderer, type Scene, type View } from './render/renderer.ts';
import type { Conditions as Weather } from './render/tempest.ts';
import { AIRFRAMES } from './sim/airframe.ts';
import { GRAVITY } from './sim/control.ts';
import { bodyAxes, createAircraft, instruments, stepFlight } from './sim/flight.ts';

/** Pixels per CSS pixel for aircraft and trees when time is short. */
const COARSE_DENSITY = 1.4;
/** Height of the aircraft's centre above whatever it touches, in metres. */
const CLEARANCE = 3;
/** Hours that pass per second while the clock runs. */
const CLOCK_PACE = 0.03;
/** How much rougher the great storm gets than an ordinary cloud. */
const STORM_TURBULENCE = 2;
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
  let craft = createAircraft([0, 1500, 0], -0.9, airframe.cruise);
  /** The first image is up, but nothing moves yet. */
  let waiting = false;
  let paused = false;
  let lostController = false;
  const autoDetail = new AutoDetail(DETAIL_SCALE.auto);
  let spin = 0;
  let internal: [number, number] = [0, 0];

  function resize() {
    const scale = settings.detail === 'auto' ? autoDetail.scale : DETAIL_SCALE[settings.detail];
    const at = (density: number): [number, number] => [
      Math.max(Math.round(canvas.clientWidth * density), 2),
      Math.max(Math.round(canvas.clientHeight * density), 2),
    ];
    const output = at(devicePixelRatio);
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
      // The new aircraft takes over in place, already at its own cruise.
      airframe = AIRFRAMES[settings.aircraft];
      const { forward } = bodyAxes(craft.attitude);
      const { attitude, position } = craft;
      const velocity = vec3.scale(forward, airframe.cruise.speed);
      craft = { ...createAircraft(position, 0, airframe.cruise), attitude, velocity };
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
        ui.choose('aircraft', settings.aircraft === 'jet' ? 'propeller' : 'jet');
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
    if (craft.recovering) return 'Too slow. Assist is recovering.';
    return craft.stalled ? 'Stalling. Let go of the stick.' : '';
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
            ground: Math.max(renderer.probe.ground, 0),
            aspect: canvas.width / canvas.height,
            sun,
            cloud: renderer.probe.cloud,
            flash: renderer.phenomena.flash,
            flicker: !stillness.matches,
          })
        : undefined;
    ui.setOnPanel(cockpit?.display === 'panel' && cockpit.viewForward[1] < 0.25);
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
        controls: craft.surfaces,
        load: craft.load,
      },
    };
  }

  /** Goes on flying somewhere else. */
  function appear(position: Vec3, heading: number) {
    craft = createAircraft(position, heading, airframe.cruise);
    camera.cut();
    renderer.cut();
    renderer.trail.clear();
  }

  function meetGround() {
    const { ground } = renderer.probe;
    const floor = Math.max(ground, 0) + CLEARANCE;
    if (craft.position[1] > floor) return;
    const { climb, bank, heading } = instruments(craft);
    if (ground > 0 || climb < -14 || Math.abs(bank) > 0.9) {
      const [x, , z] = craft.position;
      appear([x, Math.max(ground, 0) + 900, z], heading);
      ui.say(`Hit the ${ground > 0 ? 'ground' : 'water'}. Flying on.`, 2500);
      return;
    }
    // A gentle touch just skims the water.
    craft.position[1] = floor;
    craft.velocity[1] = Math.max(craft.velocity[1], 0);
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
      stepFlight(craft, airframe, input.controls, dt, {
        assist: settings.assist === 'on',
        turbulence: Math.max(renderer.probe.cloud, STORM_TURBULENCE * weather.turbulence),
        updraught: weather.updraught,
        ground: Math.max(renderer.probe.ground, 0),
        rise: renderer.probe.rise,
        detour: renderer.probe.detour,
      });
      meetGround();
      renderer.trail.advance(
        {
          position: craft.position,
          right: bodyAxes(craft.attitude).right,
          load: craft.load,
          speed: vec3.length(craft.velocity),
          afterburner: craft.afterburner,
          jet: settings.aircraft === 'jet',
        },
        dt,
      );
      spin += dt * (25 + craft.power * 60);
      if (input.power) sayPower();
      if (settings.clock === 'running') {
        settings.hour = (settings.hour + dt * CLOCK_PACE) % HOURS.max;
      }
    }
    const view = camera.update(
      craft,
      settings.aircraft,
      input.look,
      renderer.probe.ground,
      elapsed,
    );
    draw(view, dt);
    for (const distance of renderer.phenomena.lightning.heard) sound.thunder(distance);
    sound.voices(renderer.heard, view.right, dt);
    // Until then, compiling delays frames at any resolution.
    if (compiled && settings.detail === 'auto') {
      if (autoDetail.update(sinceLast, renderer.profiler.total(), devicePixelRatio)) resize();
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
      `${Math.round(1000 / frameMs)} fps, GPU ${renderer.profiler.total().toFixed(1)} ms, ${internal.join(' × ')}`,
    );
  }

  function sayPower() {
    const { throttle, afterburner, brake } = input.controls;
    const twice = input.source === 'gamepad' ? 'RB twice' : 'Shift twice';
    if (brake > 0.1) ui.say('Airbrake');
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
