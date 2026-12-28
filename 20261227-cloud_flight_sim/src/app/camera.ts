import * as quat from '../linear/quat.ts';
import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { clamp, lerp, ramp } from '../math.ts';
import type { View } from '../render/renderer.ts';
import type { AircraftModel } from '../sim/airframe.ts';
import { type Aircraft, bodyAxes, instruments } from '../sim/flight.ts';

type CameraMode = 'chase' | 'nose';

/** Chase distance and height behind each aircraft, and where its pilot's eyes are, in metres. */
const FRAMING: Record<AircraftModel, { distance: number; height: number; eye: Vec3 }> = {
  propeller: { distance: 12.5, height: 3.4, eye: [0, 1.15, -1] },
  seaplane: { distance: 10, height: 2.9, eye: [-0.27, 0.12, -1] },
  scooper: { distance: 33, height: 9.2, eye: [-0.46, 0.65, -5.2] },
  jet: { distance: 14.5, height: 4.2, eye: [0, 1.5, -6] },
};

/** How much of a bank the chase camera takes back, in radians. */
const UPRIGHT = 0.6;
/** Length of a tail as a share of the chase distance. */
const TAIL = 0.45;
const ZOOM = { min: 0.55, max: 4 };
/** Least height above the waves, and above land, in metres. */
const CLEARANCE = { chase: 1.3, nose: 0.5, land: 1.5 };
/** What the chase camera does while the aircraft floats: shares of its distance and height that it gives up. */
const AFLOAT = { closer: 0.12, lower: 0.3 };
/**
 * To show the spray of the hull and the water that it drops, the chase camera backs off, swings up by an angle in
 * radians, and moves the aircraft closer to the middle of the view.
 */
const SHOW = { farther: 0.25, lower: 0.5, swing: 0.2 };
/** Metres that a touchdown shakes the view by, per m/s, and at most. */
const SHAKE = { share: 0.02, most: 0.07 };

/** Follows the aircraft with a little lag, so manoeuvres read as motion of the aircraft. */
export class CameraRig {
  mode: CameraMode = 'chase';
  /** Width of the view as a share of its height. A narrow one shows the wings only from further away. */
  aspect = 1.6;
  #zoom = 1;
  #forward: Vec3 | undefined;
  #up: Vec3 = [0, 1, 0];
  /** Speed the camera has caught up with; it falls behind when the aircraft surges. */
  #speed = 0;
  /** From 0 in the air to 1 on the water, where the view does not follow every wave. */
  #calm = 0;
  /** How much there is to see of water behind the aircraft, from 0 to 1. */
  #show = 0;
  /** Sine of the angle at which the nose points up in the view. */
  #raised = 0;
  /** Smoothed height of the aircraft, which counts while it floats. */
  #height = 0;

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
    const flow = vec3.scale(craft.velocity, ramp(3, 15, speed) / Math.max(speed, 1));
    const ahead = chase ? vec3.normalize(vec3.add(axes.forward, flow)) : axes.forward;
    if (chase) ahead[1] *= 1 - 0.8 * this.#calm;
    const { bank, pitch } = instruments(craft);
    const upright = UPRIGHT * Math.cos(pitch) ** 2 * Math.sin(bank);
    const lean = chase
      ? vec3.lerp(
          vec3.transformQuat(axes.up, quat.fromAxisAngle(axes.forward, -upright)),
          [0, 1, 0],
          0.8 * this.#calm,
        )
      : axes.up;
    if (!this.#forward) {
      this.#forward = ahead;
      this.#up = lean;
      this.#speed = speed;
      this.#calm = craft.settled;
      this.#height = craft.position[1];
      this.#show = this.#raised = 0;
    }
    const follow = chase ? 1 - Math.exp(-dt * 3.6) : 1;
    this.#forward = vec3.normalize(vec3.lerp(this.#forward, ahead, follow));
    this.#up = vec3.normalize(vec3.lerp(this.#up, lean, follow));
    this.#speed += (speed - this.#speed) * (1 - Math.exp(-dt * 1.2));
    this.#calm += (craft.settled - this.#calm) * (1 - Math.exp(-dt * 1.5));
    this.#height += (craft.position[1] - this.#height) * (1 - Math.exp(-dt * 1.5));

    const splashing = Math.max(this.#calm * ramp(8, 25, speed), craft.tank > 0 ? craft.doors : 0);
    // Quick to look at it, and slow to lose interest.
    const interest = splashing > this.#show ? 2.5 : 0.5;
    this.#show += (splashing - this.#show) * (1 - Math.exp(-dt * interest));
    const show = chase ? this.#show : 0;

    let forward = this.#forward;
    let right = vec3.normalize(vec3.cross(forward, this.#up));
    let up = vec3.cross(right, forward);
    const raised = Math.max(vec3.dot(axes.forward, up), 0);
    this.#raised += (raised - this.#raised) * (1 - Math.exp(-dt * 6));
    const turn = quat.multiply(
      quat.fromAxisAngle(up, look.yaw),
      quat.fromAxisAngle(right, look.pitch - SHOW.swing * show),
    );
    forward = vec3.transformQuat(forward, turn);
    right = vec3.transformQuat(right, turn);
    up = vec3.transformQuat(up, turn);

    const surge = Math.min(
      Math.max((speed - this.#speed) * 0.12, -0.25 * distance),
      0.6 * distance,
    );
    const slow = this.#calm * ramp(30, 5, speed);
    // From elsewhere than behind, the aircraft is what there is to see, so it moves to the middle.
    const aside = ramp(0.2, 1, Math.hypot(look.yaw, look.pitch));
    const back =
      (distance + speed * 0.01 + surge) *
      (1 - AFLOAT.closer * slow + SHOW.farther * show) *
      clamp(1.1 / this.aspect, 1, 1.8);
    // When braking brings the aircraft closer, or its nose comes up, the tail would sink out of the view.
    const above = height * (1 + Math.min(surge / distance, 0)) - TAIL * distance * this.#raised;
    const offset = chase
      ? vec3.addScaled(
          vec3.scale(forward, -back * this.#zoom),
          up,
          above * (1 - AFLOAT.lower * slow - SHOW.lower * show) * (1 - 0.7 * aside) * this.#zoom,
        )
      : vec3.transformQuat(eye, craft.attitude);
    const [x, y, z] = craft.position;
    const sea = craft.sea?.height ?? 0;
    // The shaders draw no view from less than a metre above the mean sea.
    const lowest = Math.max(ground + CLEARANCE.land, sea + CLEARANCE[this.mode], 1);
    const steady = chase ? lerp(y, this.#height, this.#calm) : y;
    const shake = Math.min(craft.impact * SHAKE.share, SHAKE.most) * Math.sin(craft.time * 45);
    return {
      position: [x + offset[0], Math.max(steady + offset[1] + shake, lowest), z + offset[2]],
      forward,
      right,
      up,
      // Widening with speed is most of what makes fast feel fast.
      fov: (chase ? 0.95 : 1.05) + 0.42 * (1 - Math.exp(-speed / 700)),
    };
  }
}
