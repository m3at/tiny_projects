import './app/style.css';
import { Sound } from './app/audio.ts';
import { exposeTools } from './app/dev-tools.ts';
import { listen, steering } from './app/input.ts';
import { fitQuality } from './app/quality.ts';
import { Ui } from './app/ui.ts';
import { startOf } from './film/film.ts';
import { Journey } from './film/journey.ts';
import { SHOTS } from './film/shots.ts';
import { GpuUnavailable, requestGpu } from './gpu/context.ts';
import { effort } from './gpu/pass.ts';
import { LOOK, Renderer } from './renderer.ts';

const canvas = document.getElementById('view') as HTMLCanvasElement;
const state = document.getElementById('state') as HTMLElement;
const begin = document.getElementById('begin') as HTMLButtonElement;
const descent = document.getElementById('descent') as HTMLElement;
const { classList } = document.body;

/** Shows how much is loaded, 0 to 1. */
function descend(share: number) {
  descent.style.setProperty('--done', share.toFixed(3));
  descent.setAttribute('aria-valuenow', (share * 100).toFixed());
}

async function open() {
  let sound: Sound | undefined;
  let lost = false;
  const device = await requestGpu();
  void device.lost.then(({ reason, message }) => {
    if (reason === 'destroyed') return;
    console.error(message);
    state.textContent = 'The graphics card gave up. Reload the page to try again.';
    classList.remove('begun', 'ready');
    begin.disabled = true;
    lost = true;
    sound?.hush(true);
  });
  // Phones end pages that take much memory.
  const phone =
    matchMedia('(pointer: coarse)').matches && Math.min(screen.width, screen.height) < 600;
  const renderer = new Renderer(device, canvas, phone);
  // Compiling shaders takes most of the time, above all in Firefox.
  const progress = setInterval(() => {
    const { asked, done } = effort(device);
    descend(0.9 * (done / asked));
  }, 100);
  await renderer.load().finally(() => clearInterval(progress));
  descend(1);

  const journey = new Journey();
  // The address can name a scene: #eclipse
  const goToHash = () => {
    const index = SHOTS.findIndex(({ id }) => `#${id}` === location.hash);
    if (index >= 0) journey.jump(startOf(index));
  };
  goToHash();
  addEventListener('hashchange', goToHash);
  journey.onCut = () => renderer.hold();

  let ui: Ui | undefined;
  let holding = () => false;
  let last = performance.now();
  const tools = import.meta.env.DEV ? exposeTools(renderer, canvas, journey) : undefined;

  function loop(now: number) {
    if (lost) return;
    requestAnimationFrame(loop);
    if (tools?.busy) return;
    const dt = Math.min((now - last) / 1000, 0.1);
    last = now;
    fitQuality(canvas, renderer, dt);
    const world = journey.advance(dt, steering(), holding());
    const { picture } = world;
    renderer.meterGlow = !!picture;
    renderer.exposure.bias = picture?.bias ?? 0;
    renderer.exposure.fixed = picture?.stops;
    Object.assign(renderer.look, LOOK, picture?.shot.look, {
      held: picture?.held ?? 0,
      heldZoom: 1 + 0.004 * (picture?.shown ?? 0),
    });
    renderer.render(world);
    ui?.update(world);
    sound?.update(world, journey.playing || journey.mode === 'free');
  }
  requestAnimationFrame(loop);

  classList.remove('loading');
  classList.add('ready');
  begin.disabled = false;
  begin.addEventListener(
    'click',
    () => {
      sound = new Sound();
      void sound.start();
      ui = new Ui(journey, sound);
      holding = listen(canvas, journey, ui);
      const own = sound;
      journey.onSwing = () => own.swing();
      journey.playing = true;
      classList.add('begun');
      canvas.focus();
      document.addEventListener('visibilitychange', () =>
        own.hush(document.hidden || (journey.mode === 'film' && !journey.playing)),
      );
    },
    { once: true },
  );
}

open().catch((error) => {
  console.error(error);
  state.textContent =
    error instanceof GpuUnavailable
      ? 'This journey needs WebGPU, which this browser does not offer. A current Firefox, Chrome or Safari on a computer does.'
      : `Something went wrong: ${error.message}`;
});
