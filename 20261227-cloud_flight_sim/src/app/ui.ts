import type { Controls } from '../sim/control.ts';
import type { Aircraft } from '../sim/flight.ts';
import {
  type Choice,
  formatHour,
  formatSettings,
  HOURS,
  OPTIONS,
  type Settings,
} from './settings.ts';

export const element = <T extends HTMLElement>(id: string) => {
  const found = document.getElementById(id);
  if (!found) throw new Error(`#${id} missing from the page`);
  return found as T;
};

/** What can help the player at a moment, mostly about landing on water and the tanks. */
export type Topic =
  'landing' | 'fast' | 'afloat' | 'full' | 'loaded' | 'ashore' | 'empty' | 'silent';
/** What goes on for a while. `lost` is a pause because the controller went away. */
export type State = 'paused' | 'lost' | 'dropping' | 'filling' | 'slow' | 'stalling';

/** Binds the static markup of a page to the settings, instruments and messages. */
export abstract class Interface {
  readonly canvas = element<HTMLCanvasElement>('view');
  onChange: (changed: keyof Settings) => void = () => {};
  /** Everything over the image is hidden. */
  bare = false;
  protected readonly settings: Settings;
  protected readonly panel = element<HTMLFormElement>('panel');
  protected readonly hour: HTMLInputElement;
  readonly #written = new Map<string, string>();
  #status = '';
  #passing = '';
  #passingTimer = 0;
  #addressTimer = 0;

  constructor(settings: Settings) {
    this.settings = settings;
    for (const row of this.panel.querySelectorAll<HTMLFieldSetElement>('fieldset[name]')) {
      this.#addOptions(row);
    }
    this.hour = this.panel.elements.namedItem('hour') as HTMLInputElement;
    this.hour.min = String(HOURS.min);
    this.hour.max = String(HOURS.max);

    this.panel.addEventListener('submit', (e) => e.preventDefault());
    this.panel.addEventListener('input', ({ target }) => {
      const input = target as HTMLInputElement;
      const name = input.name as keyof Settings;
      Object.assign(settings, { [name]: name === 'hour' ? input.valueAsNumber : input.value });
      this.changed(name);
    });
  }

  /** The aircraft's own display takes over from the readings. */
  setInside(on: boolean) {
    document.body.classList.toggle('inside', on);
  }

  get panelOpen() {
    return !this.panel.inert;
  }

  /** Shows the state of a flight, once per frame. */
  update(
    readings: { speed: number; altitude: number },
    _stats: string,
    _flight: { craft: Aircraft; controls: Controls },
  ) {
    this.write('speed', Math.round(readings.speed * 3.6).toLocaleString('en'), 'km/h');
    this.write('altitude', Math.round(Math.max(readings.altitude, 0)).toLocaleString('en'), 'm');
    if (!this.panelOpen) return;
    this.write('time', formatHour(this.settings.hour));
    this.hour.valueAsNumber = this.settings.hour;
  }

  /** Helps the player, in words that suit the controls of the page. */
  abstract hint(topic: Topic): void;
  /** Tells what goes on, called for every frame. The tanks are full by the share `tank`. */
  abstract status(state: State | undefined, tank: number): void;

  /** Shows a passing message in place of the status, unless everything is hidden. */
  say(text: string, duration = 2000) {
    this.#show(this.bare ? '' : text, duration);
  }

  /** Whether there is a passing message. */
  get saying() {
    return this.#passing !== '';
  }

  #show(text: string, duration: number) {
    this.#passing = text;
    clearTimeout(this.#passingTimer);
    this.#passingTimer = window.setTimeout(() => {
      this.#passing = '';
      this.#showMessage();
    }, duration);
    this.#showMessage();
  }

  /** Sets the lasting message, which a new passing one covers for a moment. */
  protected lasting(text: string) {
    if (text === this.#status) return;
    this.#status = text;
    if (text) this.#passing = '';
    this.#showMessage();
  }

  /** Replaces everything with a final message. Unless there is other advice, loading the page again may help. */
  fail(text: string, advice = 'Reload to try again.', details: string[] = []) {
    document.body.className = 'failed';
    this.#passing = '';
    this.lasting(`${text}\n${advice}`);
    const small = document.createElement('small');
    small.textContent = ['', ...details].join('\n');
    element('say').append(small);
  }

  #showMessage() {
    this.write('say', this.#passing || (this.bare ? '' : this.#status));
  }

  protected changed(name: keyof Settings) {
    // Browsers refuse rapid address changes, such as from a dragged slider.
    clearTimeout(this.#addressTimer);
    this.#addressTimer = window.setTimeout(() => {
      history.replaceState(null, '', `${location.pathname}${formatSettings(this.settings)}`);
    }, 300);
    this.onChange(name);
  }

  #addOptions(fieldset: HTMLFieldSetElement) {
    const name = fieldset.name as Choice;
    for (const [value, text] of Object.entries(OPTIONS[name])) {
      const input = Object.assign(document.createElement('input'), {
        type: 'radio',
        name,
        value,
        checked: this.settings[name] === value,
      });
      const label = document.createElement('label');
      label.append(input, text);
      fieldset.append(label);
    }
  }

  /** Writes text only when it changed, to keep the DOM quiet at 60 Hz. */
  protected write(id: string, text: string, unit?: string) {
    if (this.#written.get(id) === text) return;
    this.#written.set(id, text);
    const target = element(id);
    target.textContent = text;
    if (unit) {
      const small = document.createElement('small');
      small.textContent = ` ${unit}`;
      target.append(small);
    }
  }
}
