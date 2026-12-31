import { PLACES, type Steering } from '../film/free.ts';
import type { Journey } from '../film/journey.ts';
import type { Ui } from './ui.ts';

const held = new Set<string>();
const axis = (more: readonly string[], less: readonly string[]) =>
  (more.some((k) => held.has(k)) ? 1 : 0) - (less.some((k) => held.has(k)) ? 1 : 0);

/** What the keys that are down ask of the free camera. */
export const steering = (): Steering => ({
  right: axis(['KeyD'], ['KeyA']),
  forward: axis(['KeyW', 'ArrowUp'], ['KeyS', 'ArrowDown']),
  up: axis(['KeyE', 'PageUp'], ['KeyQ', 'PageDown']),
  fast: held.has('ShiftLeft') || held.has('ShiftRight'),
  slow: held.has('AltLeft') || held.has('AltRight'),
});

/** Connects keys and pointers. Returns whether someone holds the picture. */
export function listen(canvas: HTMLCanvasElement, journey: Journey, ui: Ui) {
  const pointers = new Map<number, { x: number; y: number }>();
  const degreesPerPixel = () => {
    const { fov } = journey.mode === 'free' ? journey.free : { fov: 45 };
    return fov / innerHeight;
  };
  const spread = () => {
    const [a, b] = [...pointers.values()];
    return a && b ? Math.hypot(a.x - b.x, a.y - b.y) : 0;
  };
  canvas.addEventListener('pointerdown', (e) => {
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  });
  canvas.addEventListener('pointermove', (e) => {
    const last = pointers.get(e.pointerId);
    if (!last) return;
    const before = spread();
    const k = degreesPerPixel() / pointers.size;
    // The picture sticks to the finger.
    journey.turn((last.x - e.clientX) * k, (e.clientY - last.y) * k);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (before > 0) journey.magnify(spread() / before);
  });
  const release = (e: PointerEvent) => pointers.delete(e.pointerId);
  canvas.addEventListener('pointerup', release);
  canvas.addEventListener('pointercancel', release);
  canvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      journey.magnify(Math.exp(-e.deltaY * 0.0012));
    },
    { passive: false },
  );

  addEventListener('keydown', (e) => {
    if (!document.body.classList.contains('begun') || e.metaKey || e.ctrlKey) return;
    const control = e.target instanceof HTMLButtonElement || e.target instanceof HTMLInputElement;
    if (
      control &&
      ['Space', 'Enter', 'ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.code)
    )
      return;
    held.add(e.code);
    if (e.repeat) return;
    const actions: Record<string, () => void> = {
      Space: () => (journey.mode === 'film' ? ui.pause() : undefined),
      Enter: () => ui.switchMode(),
      ArrowLeft: () => (journey.mode === 'film' ? ui.step(-1) : undefined),
      ArrowRight: () => (journey.mode === 'film' ? ui.step(1) : undefined),
      ...Object.fromEntries(PLACES.map((_, i) => [`Digit${i + 1}`, () => journey.visit(i)])),
      KeyM: () => ui.mute(),
      KeyH: () => document.body.classList.toggle('still'),
      Escape: () => document.body.classList.remove('still'),
    };
    const action = actions[e.code];
    if (!action) return;
    e.preventDefault();
    action();
  });
  addEventListener('keyup', (e) => held.delete(e.code));
  addEventListener('blur', () => held.clear());
  return () => pointers.size > 0;
}
