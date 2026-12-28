import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { clamp, lerp } from '../math.ts';

/** Mean seconds between shooting stars ahead of the camera, and the share that light up the clouds. */
const INTERVAL = 14;
const FIREBALLS = 0.08;

type Meteor = { from: Vec3; to: Vec3; brightness: number; seconds: number; age: number };

/** Shooting stars, one at a time. */
export class Meteors {
  #meteor?: Meteor;
  #wait = 5;

  /** Direction of the head and brightness (up to 1 for all but fireballs), and where the trace ends. */
  get uniforms() {
    const m = this.#meteor;
    if (!m) return { meteor: [0, 0, 0, 0], meteorTail: [0, 0, 0] };
    const at = (seconds: number) =>
      vec3.normalize(vec3.lerp(m.from, m.to, clamp(seconds / m.seconds)));
    const level = m.brightness * Math.sin(Math.PI * Math.min(m.age / (m.seconds + 0.25), 1)) ** 0.7;
    return { meteor: [...at(m.age), level], meteorTail: at(m.age - 0.45) };
  }

  update(forward: Vec3, dt: number) {
    if (this.#meteor) {
      this.#meteor.age += dt;
      if (this.#meteor.age > this.#meteor.seconds + 0.25) this.#meteor = undefined;
    }
    this.#wait -= dt;
    if (this.#wait <= 0) this.launch(forward, Math.random() < FIREBALLS);
  }

  /** Sends one across the sky ahead. */
  launch(forward: Vec3, fireball: boolean) {
    this.#wait = -Math.log(1 - Math.random()) * INTERVAL + 2;
    const azimuth = Math.atan2(forward[0], forward[2]) + lerp(-0.7, 0.7, Math.random());
    const height = lerp(0.25, 0.6, Math.random());
    const from: Vec3 = [
      Math.sin(azimuth) * Math.cos(height),
      Math.sin(height),
      Math.cos(azimuth) * Math.cos(height),
    ];
    const heading = lerp(-1.3, 1.3, Math.random()) - Math.PI / 2;
    const side: Vec3 = [Math.cos(azimuth), 0, -Math.sin(azimuth)];
    const length = fireball ? 0.6 : lerp(0.12, 0.35, Math.random());
    const path = vec3.addScaled(
      vec3.scale(side, Math.cos(heading) * length),
      vec3.cross(from, side),
      -Math.abs(Math.sin(heading)) * length,
    );
    this.#meteor = {
      from,
      to: vec3.normalize(vec3.add(from, path)),
      brightness: fireball ? 3 : lerp(0.15, 1, Math.random() ** 2),
      seconds: fireball ? 1.6 : lerp(0.35, 0.8, Math.random()),
      age: 0,
    };
  }

  clear() {
    this.#meteor = undefined;
    this.#wait = 5;
  }
}
