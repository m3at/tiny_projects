import { clamp } from '../math.ts';
import type { Settings } from './settings.ts';
import { middleOf, onPage } from './touch-input.ts';
import { element, Interface, type State, type Topic } from './ui.ts';

/**
 * What helps the player at a moment: as few words as possible, the button that is meant, and which way the stick
 * goes.
 */
type Help = { words: string; button?: 'faster' | 'slower' | 'special'; stick?: 'push' | 'pull' };

/** Milliseconds that help stays. */
const HELPFUL = 6000;
/** CSS pixels by which the slider is longer than the way of its knob. */
const KNOB = 16;

/** The page for two thumbs: buttons that show what they do and how much of it there is, and a menu that pauses. */
export class TouchInterface extends Interface {
  /** The menu was opened or closed. */
  onMenu: () => void = () => {};
  readonly #pad = element('pad');
  readonly #special = element('special');
  readonly #view = element('camera').querySelector('use') as SVGUseElement;
  readonly #menu = element('menu');
  #levels = '';
  /** Keeps the screen on. */
  #awake?: Promise<WakeLockSentinel | undefined>;
  #before = { impact: 0, tank: 0 };

  constructor(settings: Settings) {
    super(settings);
    for (const input of this.panel.querySelectorAll<HTMLInputElement>('input[name=aircraft]')) {
      const picture = `<svg viewBox="0 0 64 52" aria-hidden="true"><use href="#${input.value}"/></svg>`;
      input.insertAdjacentHTML('afterend', picture);
    }
    // There is no click while the other thumb is down. Without a finger, as from a screen reader, there is only that.
    this.#menu.addEventListener('pointerup', () => this.togglePanel());
    this.#menu.addEventListener('click', (e) => e.detail || this.togglePanel());
    // Browsers take a finger along the slider of a turned page for one that scrolls.
    this.hour.addEventListener('touchstart', (e) => e.preventDefault());
    this.hour.addEventListener('pointerdown', (e) => this.#slide(e));
    this.hour.addEventListener('pointermove', (e) => this.#slide(e));
    document.addEventListener('visibilitychange', () => {
      if (document.hidden && this.#flying && !this.panelOpen) this.togglePanel();
    });
  }

  get #flying() {
    return document.body.classList.contains('flying');
  }

  #slide(e: PointerEvent) {
    if (!e.buttons) return;
    const { hour } = this;
    const along = (onPage(e).x - middleOf(hour).x) / (hour.offsetWidth - KNOB) + 0.5;
    const [min, max] = [Number(hour.min), Number(hour.max)];
    hour.valueAsNumber = min + clamp(along, 0, 1) * (max - min);
    hour.dispatchEvent(new Event('input', { bubbles: true }));
  }

  /** Waits for a tap, which browsers want before a page makes sound, fills the screen or turns it. */
  async invite() {
    const words = element('loading').querySelector('p') as HTMLElement;
    words.textContent = 'Tap to fly';
    // While the picture appears, a view transition covers the button and takes its clicks.
    await new Promise((resolve) => addEventListener('click', resolve, { once: true }));
    this.#fillScreen();
    document.body.classList.add('flying');
  }

  /** Whatever the browser does not allow is left out. */
  #fillScreen() {
    const nothing = () => undefined;
    // In quotes, because TypeScript does not know it and the build shortens names that seem to be our own.
    const turn = () =>
      Reflect.get(screen.orientation, 'lock')?.call(screen.orientation, 'landscape');
    document.documentElement
      .requestFullscreen?.({ navigationUI: 'hide' })
      .then(turn)
      .catch(nothing);
    this.#awake = navigator.wakeLock?.request('screen').catch(nothing);
  }

  togglePanel() {
    const open = !this.panelOpen;
    this.panel.inert = !open;
    this.#menu.ariaExpanded = String(open);
    this.#menu.ariaLabel = open ? 'Fly on' : 'Menu';
    if (open) void this.#awake?.then((lock) => lock?.release());
    else this.#fillScreen();
    this.onMenu();
  }

  override update(...[readings, stats, flight]: Parameters<Interface['update']>) {
    super.update(readings, stats, flight);
    const { craft, controls } = flight;
    const levels: [string, number][] = [
      ['--power', controls.throttle],
      ['--brake', controls.brake],
      ['--burn', Number(controls.afterburner)],
      ['--tank', craft.tank],
    ];
    const style = levels.map(([name, share]) => `${name}:${share.toFixed(2)}`).join(';');
    if (style !== this.#levels) this.#pad.setAttribute('style', style);
    this.#levels = style;
    const { aircraft } = this.settings;
    this.#pad.className = aircraft;
    // The view that a tap leads to.
    const view = document.body.classList.contains('inside') ? `#${aircraft}` : '#cabin';
    if (this.#view.getAttribute('href') !== view) this.#view.setAttribute('href', view);
    this.#special.ariaLabel = aircraft === 'jet' ? 'Afterburner' : 'Drop the water';
    this.#pad.classList.toggle('pouring', craft.doors > 0 && craft.tank > 0);

    // What a pilot would feel.
    const { impact, tank } = this.#before;
    if (craft.impact > impact + 1) navigator.vibrate?.(Math.min(10 + craft.impact * 6, 50));
    if (craft.tank === 1 && tank < 1) navigator.vibrate?.(30);
    this.#before = { impact: craft.impact, tank: craft.tank };
  }

  hint(topic: Topic) {
    const { aircraft } = this.settings;
    const scooper = aircraft === 'scooper';
    const help: Partial<Record<Topic, Help>> = {
      landing: {
        words: scooper ? 'Skim the water to fill up' : 'Land on the water',
        stick: 'push',
      },
      fast: { words: 'Slow down to land', button: 'slower' },
      afloat: scooper
        ? { words: 'Skim the water to fill up', button: 'faster', stick: 'push' }
        : { words: 'Take off', button: 'faster', stick: 'pull' },
      full: { words: 'Tanks full. Take off', button: 'faster', stick: 'pull' },
      loaded: { words: 'Drop the water', button: 'special' },
      ashore: { words: 'Back off the beach', button: 'slower' },
      empty: { words: 'Skim the water to fill up', stick: 'push' },
    };
    const given = help[topic];
    if (given) this.#help(given);
  }

  #help({ words, button, stick }: Help) {
    this.say(words, HELPFUL);
    this.#point(button, stick);
  }

  /** Whatever is said next has nothing to do with what the last words pointed at. */
  override say(text: string, duration?: number) {
    this.#point();
    super.say(text, duration);
  }

  #point(button = '', stick = '') {
    const { body } = document;
    if (body.getAttribute('data-button') !== button) body.setAttribute('data-button', button);
    if (body.getAttribute('data-stick') !== stick) body.setAttribute('data-stick', stick);
  }

  /** Full screen has no button to load the page again. */
  override fail(text: string, advice?: string, details?: string[]) {
    super.fail(text, advice ?? 'Tap to reload.', details);
    // On an iPhone, there are no clicks on what is not a button.
    if (!advice) addEventListener('pointerdown', () => location.reload());
  }

  /** The buttons and the menu show most of it. */
  status(state: State | undefined) {
    const slow = state === 'slow' || state === 'stalling';
    this.lasting(slow ? 'Too slow' : '');
    document.body.classList.toggle('slow', slow && !this.saying);
    if (!this.saying) this.#point();
  }
}
