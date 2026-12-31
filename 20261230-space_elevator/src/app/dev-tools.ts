import { pictureAt, startOf } from '../film/film.ts';
import type { Journey } from '../film/journey.ts';
import { petalsAt } from '../film/journey.ts';
import { SHOTS } from '../film/shots.ts';
import { normalize, type Vec3 } from '../linear/vec3.ts';
import { LOOK, type Renderer } from '../renderer.ts';
import { altitudeAt, dayAt, speedAt } from '../sim/climb.ts';
import { EARTH_RADIUS, weight } from '../sim/earth.ts';
import { sunAndMoon } from '../sim/sky.ts';
import type { World } from '../world.ts';

/** A still from numbers. Metres, degrees, days since the midnight before departure. */
type Pose = {
  eye?: Vec3;
  /** Altitude of the climber. It is where the camera is if left out. */
  climber?: number;
  /** 0 looks north, 90 east. */
  yaw?: number;
  pitch?: number;
  look?: Vec3;
  fov?: number;
  days?: number;
  petals?: number;
  lamps?: number;
  inside?: boolean;
  freight?: number;
  swing?: number;
  /** Fixes the exposure at this power of two. */
  stops?: number;
  bias?: number;
  /** A scene of the film instead, and how far it is, 0 to 1. */
  scene?: string;
  t?: number;
};
const RAD = Math.PI / 180;
const FRAME = 1 / 60;

function worldOf(pose: Pose, time: number, cut: boolean): World {
  const eye = pose.eye ?? [30, 5, 60];
  const days = pose.days ?? dayAt(Math.max(eye[1], 0));
  const climber = pose.climber ?? eye[1];
  const [yaw, pitch] = [(pose.yaw ?? 0) * RAD, (pose.pitch ?? 0) * RAD];
  const forward: Vec3 = pose.look
    ? normalize(pose.look.map((x, i) => x - (eye[i] as number)) as Vec3)
    : [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch)];
  const steep = Math.abs(forward[1]) > 0.999;
  return {
    view: { eye, forward, up: steep ? [0, 0, -1] : [0, 1, 0], fov: (pose.fov ?? 50) * RAD },
    cut,
    time,
    dt: FRAME,
    days,
    ...sunAndMoon(days, [eye[0], eye[1] + EARTH_RADIUS, eye[2]]),
    climber,
    climbSpeed: speedAt(dayAt(climber)),
    petals: pose.petals ?? petalsAt(days, climber),
    weight: weight(climber),
    swing: pose.swing ?? 0.12,
    lamps: pose.lamps ?? 1,
    inside: pose.inside ?? false,
    freight: pose.freight,
  };
}

const nextFrame = () => new Promise((resolve) => requestAnimationFrame(resolve));

/** Lets tools/shot.ts take pictures. */
export function exposeTools(renderer: Renderer, canvas: HTMLCanvasElement, journey: Journey) {
  const tools = { busy: false };
  const steady = { right: 0, up: 0, forward: 0, fast: false, slow: false };

  async function shoot(pose: Pose, frames: number) {
    tools.busy = true;
    document.body.classList.add('begun', 'still');
    for (const id of ['opening', 'veil', 'descent']) document.getElementById(id)?.remove();
    canvas.width = innerWidth * devicePixelRatio;
    canvas.height = innerHeight * devicePixelRatio;
    Object.assign(renderer.look, LOOK);
    renderer.exposure.fixed = pose.stops;
    renderer.exposure.bias = pose.bias ?? 0;
    const scene = SHOTS.findIndex(({ id }) => id === pose.scene);
    renderer.meterGlow = scene >= 0;
    if (scene >= 0) {
      const seconds = (SHOTS[scene]?.seconds ?? 0) * Math.min(pose.t ?? 0.5, 0.999);
      journey.mode = 'film';
      journey.playing = true;
      journey.jump(Math.max(startOf(scene) + seconds - frames * FRAME, startOf(scene)));
      renderer.exposure.bias = journey.picture().bias + (pose.bias ?? 0);
      renderer.exposure.fixed = pose.stops ?? pictureAt(startOf(scene) + seconds).stops;
      Object.assign(renderer.look, SHOTS[scene]?.look);
    }
    for (let i = 0; i < frames; i++) {
      renderer.render(
        scene >= 0
          ? journey.advance(FRAME, steady, false)
          : worldOf(pose, 100 + i * FRAME, i === 0),
      );
      // Faster than the display. The meter for the exposure needs a moment, though.
      await renderer.idle();
    }
    await nextFrame();
    await nextFrame();
    return { ...Object.fromEntries(renderer.recorder.timings), stops: renderer.exposure.stops };
  }

  Object.assign(window, { sim: { shoot, renderer, journey, altitudeAt, dayAt, SHOTS } });
  return tools;
}
