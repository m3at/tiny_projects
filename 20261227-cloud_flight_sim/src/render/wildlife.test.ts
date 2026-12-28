import { expect, test } from 'vitest';
import type { Vec3 } from '../linear/vec3.ts';
import type { Voyage } from './motion.ts';
import { type Flock, rays, type Stage, Wildlife, whale } from './wildlife.ts';

const FRAME = 1 / 60;

/** The highest speed at which any animal is seen to move, in m/s, for as long as the same number is shown. */
function fastest(seconds: number, frame: (stage: Stage, time: number) => void) {
  let [top, before]: [number, Vec3[]] = [0, []];
  for (let time = 0; time < seconds; time += FRAME) {
    const now: Vec3[] = [];
    const show: Stage['show'] = ({ model, x, y, z }) => {
      if (model !== 'shade' && model !== 'wake') now.push([x, y, z]);
    };
    frame({ show, puff: () => {} }, time);
    if (now.length === before.length) {
      for (const [i, [x, y, z]] of now.entries()) {
        const [a, b, c] = before[i] as Vec3;
        top = Math.max(top, Math.hypot(x - a, y - b, z - c) / FRAME);
      }
    }
    before = now;
  }
  return top;
}

const route: Voyage = {
  model: 'whale',
  scale: 1,
  tint: [0, 0, 0],
  accent: [0, 0, 0],
  random: 0.3,
  centre: [0, 0],
  size: [900, 500],
  bearing: 0.4,
  speed: 2,
};

test('gulls never jump, not even when a turning aircraft frightens those behind a moving boat', () => {
  const wildlife = new Wildlife();
  const pace = 150;
  const top = fastest(40, (stage, time) => {
    const drift: Vec3 = [2, 0, -3];
    const centre: Vec3 = [drift[0] * time, 9, drift[2] * time];
    const flock: Flock = { id: 'a', kind: 'gulls', centre, count: 26, spread: 20 };
    const turn = time * 0.4 - 4;
    const radius = pace / 0.4;
    const aircraft: Vec3 = [radius * Math.cos(turn) - radius, 60, radius * Math.sin(turn)];
    const velocity: Vec3 = [-pace * Math.sin(turn), 0, pace * Math.cos(turn)];
    wildlife.fly(flock, stage, aircraft, velocity, time, FRAME, drift);
  });
  expect(top).toBeLessThan(50);
});

test('sea life never jumps', () => {
  expect(fastest(200, (stage, time) => whale(route, stage, time))).toBeLessThan(12);
  expect(fastest(60, (stage, time) => rays({ x: 0, z: 0, count: 5 }, stage, time))).toBeLessThan(3);
});
