import { AIRFRAMES, type Airframe } from '../sim/airframe.ts';
import type { Controls } from '../sim/control.ts';
import { BINDINGS } from './controls.ts';
import { Pad } from './gamepad.ts';
import { type Choice, formatHour, HOURS, labelOf, type Settings } from './settings.ts';
import { element, Interface, type State, type Topic } from './ui.ts';

/** Milliseconds that it takes to notice a message, and to read each letter of it. */
const READING = { notice: 600, letter: 45 };

/** The page for keyboards and controllers: a panel to operate with either, and lists of what they do. */
export class DesktopInterface extends Interface {
  readonly #menu = element('menu');
  #device?: keyof typeof BINDINGS;
  /** When there has been time to read the passing message. */
  #readAt = 0;

  constructor(settings: Settings) {
    super(settings);
    this.#menu.addEventListener('click', () => this.togglePanel());
    // Hand the keyboard back to the aircraft after a control was used with the pointer.
    for (const target of [this.panel, this.#menu]) {
      target.addEventListener('click', (e) => {
        if (e.detail > 0) requestAnimationFrame(releaseFocus);
      });
    }
  }

  /** Whether the text at the bottom lies on an instrument panel instead of the world. */
  setOnPanel(on: boolean) {
    document.body.classList.toggle('on-panel', on);
  }

  togglePanel(open = !this.panelOpen) {
    if (open && this.bare) this.toggleBare();
    this.panel.inert = !open;
    this.#menu.textContent = open ? 'Close' : 'Menu';
    this.#menu.ariaExpanded = String(open);
    if (!open) releaseFocus();
  }

  focusFirstRow() {
    focus(this.panel.querySelector<HTMLInputElement>(':checked'));
  }

  /** Operates the open panel with a gamepad. Returns true if the button meant something. */
  navigate(button: number): boolean {
    if (!this.panelOpen) return false;
    if (button === Pad.B) {
      this.togglePanel(false);
      return true;
    }
    const rows = [...this.panel.querySelectorAll('fieldset')];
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
    if (inputs[0] === this.hour) {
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
    Object.assign(this.settings, { [name]: value });
    const input = this.panel.querySelector<HTMLInputElement>(`[name=${name}][value=${value}]`);
    if (input) input.checked = true;
    this.changed(name);
    const label = labelOf(this.settings, name);
    this.say(name === 'assist' ? `Assist ${label.toLowerCase()}` : label);
  }

  shiftHour(hours: number) {
    const hour = (this.settings.hour + hours + HOURS.max) % HOURS.max;
    this.settings.hour = hour;
    this.changed('hour');
    if (!this.panelOpen) this.say(formatHour(hour));
  }

  override update(...[readings, stats, flight]: Parameters<Interface['update']>) {
    super.update(readings, stats, flight);
    if (this.panelOpen) this.write('stats', stats);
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

  override say(text: string, duration?: number) {
    this.#readAt = performance.now() + READING.notice + READING.letter * text.length;
    super.say(text, duration);
  }

  /** The same for a value that follows the player's hand, which waits until the last message could be read. */
  #sayValue(text: string, duration?: number) {
    if (performance.now() < this.#readAt) return;
    this.say(text, duration);
    this.#readAt = 0;
  }

  /** Tells where the throttle is while it moves. `afloat` is true where the propellers can reverse. */
  tellPower({ throttle, afterburner, brake }: Controls, airframe: Airframe, afloat: boolean) {
    const twice = this.#device === 'gamepad' ? 'RB twice' : 'Shift twice';
    if (brake > 0.1) this.#sayValue(afloat ? 'Reverse' : 'Airbrake');
    else if (afterburner) this.#sayValue('Afterburner');
    else if (throttle === 1 && airframe.afterburner)
      this.#sayValue(`Full power. ${twice} for afterburner.`, 4000);
    else this.#sayValue(`${Math.round(throttle * 100)}% power`);
  }

  status(state: State | undefined, tank: number) {
    const pad = this.#device === 'gamepad';
    const resume = `Paused. ${pad ? 'View' : 'P'} to resume.`;
    // Neither full nor empty before it is.
    const level = (round: (tenths: number) => number) => `${round(tank * 10) * 10}%`;
    const words = {
      paused: resume,
      lost: pad ? resume : `Controller lost. ${resume}`,
      dropping: `Dropping, ${level(Math.ceil)} left`,
      filling: `Filling the tanks, ${level(Math.floor)}`,
      slow: 'Too slow. Assist is recovering.',
      stalling: 'Stalling. Let go of the stick.',
    };
    this.lasting(state ? words[state] : '');
  }

  hint(topic: Topic) {
    const pad = this.#device === 'gamepad';
    const { assist, aircraft } = this.settings;
    const { tank } = AIRFRAMES[aircraft];
    const takeOff = pad
      ? 'Hold RB and pull the stick to take off.'
      : 'Hold Shift and S to take off.';
    const slower = `Hold ${pad ? 'LB' : 'Space'} to`;
    // Without assist, nothing would end a dive to the water, and holding the nose down there ends under it.
    const down =
      assist === 'on' ? `${pad ? 'Push the stick' : 'Hold W'} down to` : 'Slow down and skim';
    const skim =
      assist === 'on'
        ? `Hold ${pad ? 'RB and push the stick' : 'Shift and W'}`
        : 'Skim along at 90 to 200 km/h';
    const words = {
      landing: `${down} the water ${tank ? 'until the tanks are full' : 'to land'}.`,
      fast: `Too much power to land. ${slower} slow down.`,
      afloat: tank ? `${skim} to fill the tanks.` : takeOff,
      full: `Tanks full. ${takeOff}`,
      loaded: `${pad ? 'Press RB twice' : 'Hold G'} to drop the water.`,
      ashore: `${slower} back off the beach.`,
      empty: 'The tanks are empty. Skim the water to fill them.',
      silent: 'Click or press a letter key for sound.',
    };
    this.say(words[topic], topic === 'empty' ? 4000 : topic === 'silent' ? 5000 : 6000);
  }

  toggleBare() {
    this.togglePanel(false);
    const bare = !this.bare;
    // Nothing is said while all is hidden, so this comes just before.
    this.bare = false;
    this.say(bare ? 'Press H to show the controls' : '');
    this.bare = bare;
    document.body.classList.toggle('bare', bare);
  }
}

const releaseFocus = () => (document.activeElement as HTMLElement | null)?.blur();

/** Focuses with a visible ring, which browsers otherwise reserve for the keyboard. */
const focus = (input?: HTMLInputElement | null) =>
  input?.focus({ focusVisible: true } as FocusOptions);
