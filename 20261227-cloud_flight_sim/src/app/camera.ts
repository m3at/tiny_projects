import * as quat from '../linear/quat.ts';
import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { clamp } from '../math.ts';
import type { View } from '../render/renderer.ts';
import type { AircraftModel } from '../sim/airframe.ts';
import { type Aircraft, bodyAxes, instruments } from '../sim/flight.ts';

type CameraMode = 'chase' | 'nose';

/** Chase distance and height behind each aircraft, and where its pilot's eyes are, in metres. */
const FRAMING: Record<AircraftModel, { distance: number; height: number; eye: Vec3 }> = {
  propeller: { distance: 12.5, height: 3.4, eye: [0, 1.15, -1] },
  jet: { distance: 14.5, height: 4.2, eye: [0, 1.5, -6] },
};

/** How much of a bank the chase camera takes back, in radians. */
const UPRIGHT = 0.6;
const ZOOM = { min: 0.55, max: 4 };

/** Follows the aircraft with a little lag, so manoeuvres read as motion of the aircraft. */
export class CameraRig {
  mode: CameraMode = 'chase';
  #zoom = 1;
  #forward: Vec3 | undefined;
  #up: Vec3 = [0, 1, 0];
  /** Speed the camera has caught up with; it falls behind when the aircraft surges. */
  #speed = 0;

  /** Forgets the smoothed motion, for use after teleporting the aircraft. */
  cut() {
    this.#forward = undefined;
  }

  zoomBy(factor: number) {
    this.#zoom = clamp(this.#zoom * factor, ZOOM.min, ZOOM.max);
  }

  resetZoom() {
    this.#zoom = 1;
  }

  /** `ground` is the terrain height near the aircraft, negative over water. */
  update(
    craft: Aircraft,
    model: AircraftModel,
    look: { yaw: number; pitch: number },
    ground: number,
    dt: number,
  ): View {
    const axes = bodyAxes(craft.attitude);
    const chase = this.mode === 'chase';
    const speed = vec3.length(craft.velocity);
    const { distance, height, eye } = FRAMING[model];

    // The chase camera looks between the nose and the flight path. It leans only partly into a bank,
    // which keeps the horizon readable, but turns over together with the aircraft.
    const flow = vec3.scale(craft.velocity, 1 / Math.max(speed, 1));
    const ahead = chase ? vec3.normalize(vec3.add(axes.forward, flow)) : axes.forward;
    const { bank, pitch } = instruments(craft);
    const upright = UPRIGHT * Math.cos(pitch) ** 2 * Math.sin(bank);
    const lean = chase
      ? vec3.transformQuat(axes.up, quat.fromAxisAngle(axes.forward, -upright))
      : axes.up;
    if (!this.#forward) {
      this.#forward = ahead;
      this.#up = lean;
      this.#speed = speed;
    }
    const follow = chase ? 1 - Math.exp(-dt * 3.6) : 1;
    this.#forward = vec3.normalize(vec3.lerp(this.#forward, ahead, follow));
    this.#up = vec3.normalize(vec3.lerp(this.#up, lean, follow));
    this.#speed += (speed - this.#speed) * (1 - Math.exp(-dt * 1.2));

    let forward = this.#forward;
    let right = vec3.normalize(vec3.cross(forward, this.#up));
    let up = vec3.cross(right, forward);
    const turn = quat.multiply(
      quat.fromAxisAngle(up, look.yaw),
      quat.fromAxisAngle(right, look.pitch),
    );
    forward = vec3.transformQuat(forward, turn);
    right = vec3.transformQuat(right, turn);
    up = vec3.transformQuat(up, turn);

    const surge = Math.min(
      Math.max((speed - this.#speed) * 0.12, -0.25 * distance),
      0.6 * distance,
    );
    const offset = chase
      ? vec3.addScaled(
          vec3.scale(forward, -(distance + speed * 0.01 + surge) * this.#zoom),
          up,
          height * this.#zoom,
        )
      : vec3.transformQuat(eye, craft.attitude);
    const [x, y, z] = craft.position;
    const lowest = Math.max(ground, 0) + 1.5;
    return {
      position: [x + offset[0], Math.max(y + offset[1], lowest), z + offset[2]],
      forward,
      right,
      up,
      // Widening with speed is most of what makes fast feel fast.
      fov: (chase ? 0.95 : 1.05) + 0.42 * (1 - Math.exp(-speed / 700)),
    };
  }
}
