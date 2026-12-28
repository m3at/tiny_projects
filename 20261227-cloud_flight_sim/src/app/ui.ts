import { BINDINGS } from './controls.ts';
import { Pad } from './gamepad.ts';
import {
  CHOICES,
  type Choice,
  formatHour,
  formatSettings,
  HOURS,
  labelOf,
  OPTIONS,
  type Settings,
} from './settings.ts';

const element = <T extends HTMLElement>(id: string) => {
  const found = document.getElementById(id);
  if (!found) throw new Error(`#${id} missing from index.html`);
  return found as T;
};

/** Binds the static markup in index.html to the settings, instruments and messages. */
export class Interface {
  readonly canvas = element<HTMLCanvasElement>('view');
  onChange: (changed: keyof Settings) => void = () => {};
  readonly #settings: Settings;
  readonly #panel = element<HTMLFormElement>('panel');
  readonly #menu = element('menu');
  readonly #hour: HTMLInputElement;
  readonly #written = new Map<string, string>();
  #device?: keyof typeof BINDINGS;
  #bare = false;
  #status = '';
  #passing = '';
  #passingTimer = 0;
  #addressTimer = 0;

  constructor(settings: Settings) {
    this.#settings = settings;
    for (const name of CHOICES) this.#addOptions(name);
    this.#hour = this.#panel.elements.namedItem('hour') as HTMLInputElement;
    this.#hour.min = String(HOURS.min);
    this.#hour.max = String(HOURS.max);

    this.#panel.addEventListener('submit', (e) => e.preventDefault());
    this.#panel.addEventListener('input', ({ target }) => {
      const input = target as HTMLInputElement;
      const name = input.name as keyof Settings;
      Object.assign(settings, { [name]: name === 'hour' ? input.valueAsNumber : input.value });
      this.#changed(name);
    });
    this.#menu.addEventListener('click', () => this.togglePanel());
    // Hand the keyboard back to the aircraft after a control was used with the pointer.
    for (const target of [this.#panel, this.#menu]) {
      target.addEventListener('click', (e) => {
        if (e.detail > 0) requestAnimationFrame(releaseFocus);
      });
    }
  }

  /** Everything over the image is hidden. */
  get bare() {
    return this.#bare;
  }

  /** The aircraft's own display takes over from the readings. */
  setInside(on: boolean) {
    document.body.classList.toggle('inside', on);
  }

  /** Whether the text at the bottom lies on an instrument panel instead of the world. */
  setOnPanel(on: boolean) {
    document.body.classList.toggle('on-panel', on);
  }

  get panelOpen() {
    return !this.#panel.inert;
  }

  togglePanel(open = !this.panelOpen) {
    if (open && this.#bare) this.toggleBare();
    this.#panel.inert = !open;
    this.#menu.textContent = open ? 'Close' : 'Menu';
    this.#menu.ariaExpanded = String(open);
    if (!open) releaseFocus();
  }

  focusFirstRow() {
    focus(this.#panel.querySelector<HTMLInputElement>(':checked'));
  }

  /** Operates the open panel with a gamepad. Returns true if the button meant something. */
  navigate(button: number): boolean {
    if (!this.panelOpen) return false;
    if (button === Pad.B) {
      this.togglePanel(false);
      return true;
    }
    const rows = [...this.#panel.querySelectorAll('fieldset')];
    const row = rows.findIndex((r) => r.contains(document.activeElement));
    const vertical = Number(button === Pad.Down) - Number(button === Pad.Up);
    const horizontal = Number(button === Pad.Right) - Number(button === Pad.Left);
    // Options apply as they are reached, so there is nothing to confirm with A.
    if (!vertical && !horizontal) return button === Pad.A;
    const to = rows[row < 0 ? 0 : (row + vertical + rows.length) % rows.length];
    if (row < 0 || vertical) {
      focus(to?.querySelector<HTMLInputElement>('[type="range"], :checked'));
      return true;
    }
    const inputs = [...(to?.querySelectorAll('input') ?? [])];
    if (inputs[0] === this.#hour) {
      this.shiftHour(horizontal * 0.25);
    } else {
      const next = inputs[inputs.findIndex((i) => i.checked) + horizontal];
      next?.click();
      focus(next);
    }
    return true;
  }

  /** Changes a setting from a shortcut and names its new value. */
  choose<K extends Choice>(name: K, value: Settings[K]) {
    Object.assign(this.#settings, { [name]: value });
    const input = this.#panel.querySelector<HTMLInputElement>(`[name=${name}][value=${value}]`);
    if (input) input.checked = true;
    this.#changed(name);
    const label = labelOf(this.#settings, name);
    this.say(name === 'assist' ? `Assist ${label.toLowerCase()}` : label);
  }

  shiftHour(hours: number) {
    const hour = (this.#settings.hour + hours + HOURS.max) % HOURS.max;
    this.#settings.hour = hour;
    this.#changed('hour');
    if (!this.panelOpen) this.say(formatHour(hour));
  }

  update(readings: { speed: number; altitude: number }, stats: string) {
    this.#write('speed', Math.round(readings.speed * 3.6).toLocaleString('en'), 'km/h');
    this.#write('altitude', Math.round(Math.max(readings.altitude, 0)).toLocaleString('en'), 'm');
    if (!this.panelOpen) return;
    this.#write('time', formatHour(this.#settings.hour));
    this.#write('stats', stats);
    this.#hour.valueAsNumber = this.#settings.hour;
  }

  /** Lists the controls of the device in use, and the essential ones on screen if `hints`. */
  describe(device: keyof typeof BINDINGS, hints: boolean) {
    element('hints').classList.toggle('away', !hints || this.panelOpen);
    if (this.#device === device) return;
    this.#device = device;
    const list = (bindings: (typeof BINDINGS)[typeof device]) =>
      bindings.map(([inputs, action]) => {
        const row = document.createElement('div');
        const [term, details] = [document.createElement('dt'), document.createElement('dd')];
        term.textContent = inputs;
        details.textContent = action;
        row.append(term, details);
        return row;
      });
    element('hints').replaceChildren(...list(BINDINGS[device].slice(0, 3)));
    element('keys').replaceChildren(...list(BINDINGS[device]));
    element('missing').hidden = device === 'gamepad';
  }

  /** Shows a passing message in place of the status, unless everything is hidden. */
  say(text: string, duration = 2000) {
    this.#show(this.#bare ? '' : text, duration);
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
  status(text: string) {
    if (text === this.#status) return;
    this.#status = text;
    if (text) this.#passing = '';
    this.#showMessage();
  }

  /** Replaces everything with a final message. */
  fail(text: string) {
    document.body.className = 'failed';
    this.#passing = '';
    this.status(text);
  }

  toggleBare() {
    this.#bare = document.body.classList.toggle('bare');
    this.togglePanel(false);
    this.#show(this.#bare ? 'Press H to show the controls' : '', 2000);
  }

  #showMessage() {
    this.#write('say', this.#passing || (this.#bare ? '' : this.#status));
  }

  #changed(name: keyof Settings) {
    // Browsers refuse rapid address changes, such as from a dragged slider.
    clearTimeout(this.#addressTimer);
    this.#addressTimer = window.setTimeout(() => {
      history.replaceState(null, '', `${location.pathname}${formatSettings(this.#settings)}`);
    }, 300);
    this.onChange(name);
  }

  #addOptions(name: Choice) {
    const fieldset = this.#panel.querySelector(`fieldset[name=${name}]`) as HTMLFieldSetElement;
    for (const [value, text] of Object.entries(OPTIONS[name])) {
      const input = Object.assign(document.createElement('input'), {
        type: 'radio',
        name,
        value,
        checked: this.#settings[name] === value,
      });
      const label = document.createElement('label');
      label.append(input, text);
      fieldset.append(label);
    }
  }

  /** Writes text only when it changed, to keep the DOM quiet at 60 Hz. */
  #write(id: string, text: string, unit?: string) {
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

const releaseFocus = () => (document.activeElement as HTMLElement | null)?.blur();

/** Focuses with a visible ring, which browsers otherwise reserve for the keyboard. */
const focus = (input?: HTMLInputElement | null) =>
  input?.focus({ focusVisible: true } as FocusOptions);
