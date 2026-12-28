/** Button numbers of the standard mapping, as printed on an Xbox controller. */
export const Pad = {
  A: 0,
  B: 1,
  X: 2,
  Y: 3,
  LB: 4,
  RB: 5,
  LT: 6,
  RT: 7,
  View: 8,
  Menu: 9,
  LeftStick: 10,
  RightStick: 11,
  Up: 12,
  Down: 13,
  Left: 14,
  Right: 15,
} as const;

const STICK_DEADZONE = 0.08;
const TRIGGER_DEADZONE = 0.03;

const deadzone = (v: number, dz: number) =>
  Math.abs(v) < dz ? 0 : (v - Math.sign(v) * dz) / (1 - dz);

// macOS presents some Xbox controllers to Firefox as an Xbox 360 pad without the standard mapping.
// These are its raw buttons in standard order; the triggers are axes.
const COMPATIBILITY_BUTTONS = [11, 12, 13, 14, 8, 9, -1, -1, 5, 4, 6, 7, 0, 1, 2, 3, 10];

const isCompatibilityPad = ({ mapping, id, buttons, axes }: Gamepad) =>
  mapping === '' &&
  /^045e-028e-GamePad-\d+$/i.test(id) &&
  buttons.length === 15 &&
  axes.length === 6;

type Sticks = { x: number; y: number; lookX: number; lookY: number; lt: number; rt: number };

/** Reads the first usable gamepad in standard terms, with dead zones applied. */
export class GamepadReader {
  /** Empty without a gamepad. */
  id = '';
  /** A controller is connected, but in a layout this cannot read. */
  unknown = false;
  sticks: Sticks = { x: 0, y: 0, lookX: 0, lookY: 0, lt: 0, rt: 0 };
  #down: boolean[] = [];
  #before: boolean[] = [];
  #triggerSeen = [false, false];

  held(button: number) {
    return this.#down[button] ?? false;
  }

  /** Buttons that went down since the last poll. */
  pressed(): number[] {
    return this.#down.flatMap((down, i) => (down && !this.#before[i] ? [i] : []));
  }

  /** Returns true when a gamepad was connected, swapped or removed. */
  poll(): boolean {
    const pads = navigator.getGamepads().filter((p) => p?.connected);
    const pad =
      pads.find((p) => p?.mapping === 'standard') ?? pads.find((p) => p && isCompatibilityPad(p));
    this.unknown = pads.length > 0 && !pad;
    const id = pad?.id ?? '';
    const changed = id !== this.id;
    this.id = id;
    const raw = !!pad && isCompatibilityPad(pad);
    const down = raw
      ? COMPATIBILITY_BUTTONS.map((i) => pad.buttons[i]?.pressed ?? false)
      : (pad?.buttons.map((b) => b.pressed) ?? []);
    if (changed) this.#triggerSeen.fill(false);
    // A button already held while connecting is not a press.
    this.#before = changed ? down : this.#down;
    this.#down = down;

    const axis = (i: number) => deadzone(pad?.axes[i] ?? 0, STICK_DEADZONE);
    const trigger = (i: 0 | 1) => {
      if (!raw) return deadzone(pad?.buttons[Pad.LT + i]?.value ?? 0, TRIGGER_DEADZONE);
      // These axes report 0 until first touched; afterwards -1 is released and 1 fully pressed.
      const value = pad.axes[4 + i] ?? 0;
      if (value !== 0) this.#triggerSeen[i] = true;
      return this.#triggerSeen[i] ? deadzone((value + 1) / 2, TRIGGER_DEADZONE) : 0;
    };
    this.sticks = {
      x: axis(0),
      y: axis(1),
      lookX: axis(2),
      lookY: axis(3),
      lt: trigger(0),
      rt: trigger(1),
    };
    return changed;
  }
}
