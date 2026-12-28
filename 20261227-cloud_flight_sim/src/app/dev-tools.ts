import * as quat from '../linear/quat.ts';
import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { moonDirection, sunDirection } from '../render/celestial.ts';
import type { Renderer, Scene, View } from '../render/renderer.ts';
import type { AircraftModel } from '../sim/airframe.ts';
import { bodyAxes } from '../sim/flight.ts';
import type { Settings } from './settings.ts';

type Host = {
  renderer: Renderer;
  device: GPUDevice;
  draw: (view: View, dt: number, override?: Partial<Scene>) => void;
  stop: () => void;
  appear: (position: Vec3, heading: number) => void;
  settings: Settings;
  resolution: () => [number, number];
};

/** A reproducible camera and scene, as used by tools/shot.ts. Angles are in radians. */
const pose = {
  x: 0,
  y: 1200,
  z: 0,
  yaw: 0,
  pitch: 0,
  roll: 0,
  sunAzimuth: 0.8,
  sunHeight: 0.6,
  /** Hour of the day, which places the sun and the moon instead when it is not negative. */
  hour: -1,
  moonAzimuth: 2,
  moonHeight: 0.6,
  coverage: 0.55,
  storm: 0,
  cirrus: 0.5,
  wind: 8,
  /** Camera velocity in m/s along its view direction. */
  speed: 0,
  /** How fast it turns to the right, in rad/s. */
  yawRate: 0,
  /** Orbits the camera around a visible aircraft at this distance. */
  aircraft: 0,
  /** Turns the aircraft about the vertical; 0 shows it from behind. Use `pitch` for elevation. */
  orbit: 0,
  bank: 0,
  /** Whether the camera is behind its canopy. */
  inside: false,
  model: 'propeller' as AircraftModel,
  afterburner: 0,
  controls: { pitch: 0, roll: 0, yaw: 0 },
  load: 1,
  /** Seconds of past flight to leave a trail for, at `trailSpeed` m/s, turning at `trailTurn` rad/s. */
  trail: 0,
  trailSpeed: 335,
  trailTurn: 0,
  /** Seconds before the final frame at which lightning strikes the nearest cell ahead; 0 for never. */
  strike: 0,
  bolt: false,
  /** 1 stands the great storm at the origin. */
  tempest: 0,
  /** Seconds before the final frame at which a shooting star sets out; 0 for never. */
  meteor: 0,
  fireball: false,
  noctilucent: false,
  aurora: false,
};
type Pose = typeof pose;

const towards = (azimuth: number, height: number): Vec3 => [
  Math.sin(azimuth) * Math.cos(height),
  Math.sin(height),
  -Math.cos(azimuth) * Math.cos(height),
];

/** Adds `window.sim` for scripted captures. Only loaded by the dev server. */
export function exposeDevTools(host: Host) {
  const { renderer, device, draw, stop, settings } = host;
  const frame = (p: Pose, seconds: number) => {
    const yaw = p.yaw + p.yawRate * seconds;
    const attitude = quat.fromAttitude(yaw, p.pitch, -p.roll);
    const axes = bodyAxes(attitude);
    const travelled = vec3.scale(axes.forward, p.speed * seconds);
    const view: View = {
      ...axes,
      position: [p.x + travelled[0], p.y + travelled[1], p.z + travelled[2]],
      fov: 1,
    };
    const turn = quat.fromAttitude(p.yaw - p.orbit, 0, -p.bank);
    draw(view, 1 / 60, {
      sun: p.hour < 0 ? towards(p.sunAzimuth, p.sunHeight) : sunDirection(p.hour),
      moon: p.hour < 0 ? towards(p.moonAzimuth, p.moonHeight) : moonDirection(p.hour),
      coverage: p.coverage,
      storm: p.storm,
      cirrus: p.cirrus,
      wind: p.wind,
      tempest: p.tempest,
      velocity: vec3.scale(axes.forward, p.speed),
      inside: p.inside,
      aircraft: {
        ...bodyAxes(turn),
        model: p.model,
        afterburner: p.afterburner,
        controls: p.controls,
        load: p.load,
        offset: vec3.scale(axes.forward, p.aircraft),
        spin: seconds * 80,
        visible: p.aircraft > 0,
      },
    });
  };

  /** Lays down the path that would have led to where the aircraft is. */
  const layTrail = (p: Pose, seconds: number) => {
    renderer.trail.clear();
    const travelled = p.speed * seconds;
    const ahead = vec3.transformQuat(
      [0, 0, -p.aircraft - travelled],
      quat.multiply(quat.fromAxisAngle([0, 1, 0], -p.yaw), quat.fromAxisAngle([1, 0, 0], p.pitch)),
    );
    const end = [p.x + ahead[0], p.y + ahead[1], p.z + ahead[2]] as const;
    const steps = Math.ceil(p.trail * 60);
    const points = [];
    let [x, z] = [end[0], end[2]];
    for (let i = 0; i <= steps; i++) {
      const heading = p.yaw - p.orbit - (p.trailTurn * i) / 60;
      points.push({
        position: [x, end[1], z] as Vec3,
        right: [Math.cos(heading), 0, Math.sin(heading)] as Vec3,
        load: p.load,
        speed: p.trailSpeed,
        afterburner: p.afterburner,
        jet: p.model === 'jet',
      });
      x -= (Math.sin(heading) * p.trailSpeed) / 60;
      z += (Math.cos(heading) * p.trailSpeed) / 60;
    }
    for (const point of points.reverse()) renderer.trail.advance(point, 1 / 60);
  };

  const sim = {
    /** Moves the running flight, as tools/tour.ts does. The great storm stands at the origin. */
    async visit(at: Vec3, heading: number, changes: Partial<Settings>) {
      await renderer.complete();
      Object.assign(settings, changes);
      host.appear(at, heading);
      renderer.restart();
      renderer.tempest.centre = undefined;
      if (settings.weather !== 'tempest') return;
      renderer.tempest.place([0, 0], Math.PI / 2);
    },
    /** GPU time in ms, also per pass, and the internal resolution at this moment. */
    measure: () => ({
      gpu: renderer.profiler.total(),
      resolution: host.resolution().join('×'),
      passes: Object.fromEntries(renderer.profiler.timings),
    }),
    /** Renders a converged still. Unspecified parameters keep their previous value. */
    async shoot(changes: Partial<Pose>, frames = 48) {
      await renderer.complete();
      stop();
      document.body.classList.add('bare');
      Object.assign(pose, changes);
      renderer.restart();
      renderer.tempest.centre = undefined;
      if (pose.tempest) {
        renderer.tempest.place([0, 0], Math.PI / 2);
      }
      renderer.rare.show(pose.noctilucent, pose.aurora);
      for (let i = 0; i < frames; i++) {
        layTrail(pose, (i - frames) / 60);
        frame(pose, (i - frames) / 60);
        if (frames - i === Math.round(pose.strike * 60)) renderer.phenomena.strike(pose.bolt);
        if (frames - i === Math.round(pose.meteor * 60)) {
          renderer.meteors.launch(towards(pose.yaw, 0), pose.fireball);
        }
        await new Promise(requestAnimationFrame);
      }
      await device.queue.onSubmittedWorkDone();
      return Object.fromEntries(renderer.profiler.timings);
    },
  };
  Object.assign(window, { sim });
}
