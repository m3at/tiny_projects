import { afterEach, expect, test, vi } from 'vitest';
import { GamepadReader, Pad } from './gamepad.ts';

const button = (value: number) => ({ value, pressed: value > 0.1, touched: value > 0 });

function plugIn(pad: { mapping: string; id: string; axes: number[]; buttons: number[] } | null) {
  const pads = pad ? [{ ...pad, connected: true, buttons: pad.buttons.map(button) }] : [];
  vi.stubGlobal('navigator', { getGamepads: () => pads });
}
afterEach(() => vi.unstubAllGlobals());

const standard = (axes = [0, 0, 0, 0], pressed: Record<number, number> = {}) => ({
  mapping: 'standard',
  id: 'Xbox Wireless Controller',
  axes,
  buttons: Array.from({ length: 17 }, (_, i) => pressed[i] ?? 0),
});
const compatibility = (axes = [0, 0, 0, 0, 0, 0], pressed: number[] = []) => ({
  mapping: '',
  id: '045e-028e-GamePad-1',
  axes,
  buttons: Array.from({ length: 15 }, (_, i) => Number(pressed.includes(i))),
});

test('drift inside the dead zone is ignored and full travel is reached', () => {
  const reader = new GamepadReader();
  plugIn(standard([0.05, -1, 0, 0.07], { [Pad.RT]: 1, [Pad.LT]: 0.02 }));
  reader.poll();
  expect(reader.sticks).toEqual({ x: 0, y: -1, lookX: 0, lookY: 0, lt: 0, rt: 1 });
});

test('a press is reported once, and not for buttons held while connecting', () => {
  const reader = new GamepadReader();
  plugIn(standard([0, 0, 0, 0], { [Pad.X]: 1 }));
  expect(reader.poll()).toBe(true);
  expect(reader.pressed()).toEqual([]);
  plugIn(standard());
  expect(reader.poll()).toBe(false);
  plugIn(standard([0, 0, 0, 0], { [Pad.X]: 1 }));
  reader.poll();
  expect(reader.pressed()).toEqual([Pad.X]);
  reader.poll();
  expect(reader.pressed()).toEqual([]);
  plugIn(null);
  expect(reader.poll()).toBe(true);
  expect(reader.id).toBe('');
});

test('the macOS compatibility pad reads like a standard one', () => {
  const reader = new GamepadReader();
  plugIn(compatibility([0, 0, 0, 0, 0, 0], [13, 2]));
  reader.poll();
  expect(reader.held(Pad.X)).toBe(true);
  expect(reader.held(Pad.Left)).toBe(true);
  // Untouched triggers report 0, which must not count as half pressed.
  expect(reader.sticks.rt).toBe(0);
  plugIn(compatibility([0, 0, 0, 0, -1, 1]));
  reader.poll();
  expect(reader.sticks).toMatchObject({ lt: 0, rt: 1 });
});
