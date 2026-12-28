import * as quat from '../linear/quat.ts';
import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { moonDirection, sunDirection } from '../render/celestial.ts';
import { Meteors } from '../render/meteors.ts';
import type { Renderer, Scene, View } from '../render/renderer.ts';
import { stormCells } from '../render/storm.ts';
import { AIRFRAMES, type AircraftModel, type Airframe } from '../sim/airframe.ts';
import type { Controls } from '../sim/control.ts';
import { type Aircraft, bodyAxes, instruments } from '../sim/flight.ts';
import type { FlightSound } from './audio.ts';
import type { CameraRig } from './camera.ts';
import type { Settings } from './settings.ts';

type Host = {
  renderer: Renderer;
  device: GPUDevice;
  draw: (view: View, dt: number, override?: Partial<Scene>) => void;
  stop: () => void;
  appear: (position: Vec3, heading: number) => void;
  settings: Settings;
  resolution: () => [number, number];
  /** Flies, draws and sounds one frame, seen by `film` instead of the camera of the game if that is given. */
  fly: (dt: number, controls: Controls, film?: (view: View, craft: Aircraft) => View) => Aircraft;
  sound: FlightSound;
  /** Starts over with the aircraft of the settings and a changed state. */
  begin: (changes: Partial<Aircraft>) => void;
  camera: CameraRig;
  look: { yaw: number; pitch: number };
};

/** Where and how a scripted flight begins. Angles are in radians. */
type Start = {
  at: Vec3;
  heading: number;
  pitch: number;
  bank: number;
  speed: number;
  /** Share of the tanks that is full. */
  tank: number;
  settings: Partial<Settings>;
  camera: CameraRig['mode'];
  /** Where the camera looks from: angles as if dragged. */
  look: { yaw: number; pitch: number };
  zoom: number;
};

type Span = [from: number, until: number];
const within = ([from, until]: Span, time: number) => time >= from && time < until;

/** Metres that an aircraft has climbed since it left the water. */
const climbed = ([, until]: Span, time: number) => 4 * Math.max(time - until, 0);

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
  /** Height of the view in radians. */
  fov: 1,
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
  controls: { pitch: 0, roll: 0, yaw: 0, doors: 0, probes: 0 },
  load: 1,
  /** Above 0, the aircraft sits in the water, 1 as deep as at rest. */
  immersion: 0,
  /** How fast the tanks were being emptied along the trail, from 0 to 1. */
  pour: 0,
  /** From when until when the hull is in the water and the tanks are being emptied: seconds after the final frame. */
  afloat: [-1e3, 1e3] as Span,
  pouring: [-1e3, 1e3] as Span,
  /** Speed in m/s at which the hull meets the water. */
  impact: 0,
  scoop: 0,
  /** Whether the camera keeps up with the aircraft at `trailSpeed`. */
  follow: false,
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

  const everything = async () => {
    await renderer.complete();
    await renderer.rest;
  };

  /** The camera and the aircraft at a time after the final frame. */
  const place = (p: Pose, seconds: number) => {
    const axes = bodyAxes(quat.fromAttitude(p.yaw + p.yawRate * seconds, p.pitch, -p.roll));
    const heading = quat.fromAttitude(p.yaw - p.orbit);
    const moved = p.follow
      ? vec3.scale(bodyAxes(heading).forward, p.trailSpeed * seconds)
      : vec3.scale(axes.forward, p.speed * seconds);
    const view: View = { ...axes, position: vec3.add([p.x, p.y, p.z], moved), fov: p.fov };
    const position = vec3.addScaled(view.position, axes.forward, p.aircraft);
    const immersion = within(p.afloat, seconds) ? p.immersion : 0;
    const { hull }: Airframe = AIRFRAMES[p.model];
    if (p.immersion && hull) {
      const depth = p.immersion * (hull.waterline - hull.keel);
      position[1] = renderer.probe.sea.height - hull.keel - depth + climbed(p.afloat, seconds);
    }
    return { view, position, immersion };
  };
  const frame = (p: Pose, seconds: number) => {
    const { view, position, immersion } = place(p, seconds);
    const heading = p.yaw - p.orbit;
    const [x, z] = immersion ? renderer.probe.sea.slope : [0, 0];
    const [sin, cos] = [Math.sin(heading), Math.cos(heading)];
    const turn = quat.fromAttitude(heading, x * sin - z * cos, x * cos + z * sin - p.bank);
    draw(view, 1 / 60, {
      sun: p.hour < 0 ? towards(p.sunAzimuth, p.sunHeight) : sunDirection(p.hour),
      moon: p.hour < 0 ? towards(p.moonAzimuth, p.moonHeight) : moonDirection(p.hour),
      coverage: p.coverage,
      storm: p.storm,
      cirrus: p.cirrus,
      wind: p.wind,
      tempest: p.tempest,
      velocity: vec3.scale(view.forward, p.speed),
      inside: p.inside,
      aircraft: {
        ...bodyAxes(turn),
        model: p.model,
        afterburner: p.afterburner,
        controls: p.controls,
        load: p.load,
        immersion,
        offset: vec3.subtract(position, view.position),
        spin: seconds * 80,
        visible: p.aircraft > 0,
      },
    });
  };

  /** Starts noise, waves and wind over, so that the same scene renders the same way, without a great storm. */
  const restart = () => {
    renderer.cut();
    Object.assign(renderer.clock, { index: 0, time: 0, drift: [0, 0] });
    Object.assign(renderer, { meteors: new Meteors() });
    renderer.phenomena.lightning.clear();
    renderer.tempest.centre = undefined;
  };

  /** Lightning in the great storm, or in the nearest rainy cell ahead. */
  const strike = (p: Pose) => {
    const { lightning } = renderer.phenomena;
    const { centre } = renderer.tempest;
    const { view } = place(p, 0);
    if (centre) {
      lightning.strikeWithin(centre, view.position, p.bolt ? 0.2 : 0.5);
      return;
    }
    const { drift } = renderer.clock;
    const [x, z] = [view.position[0] - drift[0], view.position[2] - drift[1]];
    const [cell] = stormCells(x, z, p.coverage, p.storm)
      .map((c) => ({ c, distance: Math.hypot(c.x - x, c.z - z) }))
      .filter(({ c, distance }) => {
        const ahead = (c.x - x) * view.forward[0] + (c.z - z) * view.forward[2];
        return ahead > 0.8 * distance && c.rain > 0;
      })
      .sort((a, b) => a.distance - b.distance);
    if (cell) lightning.strike(cell.c, p.bolt);
  };

  /** Lays down the path that would have led to where the aircraft is. */
  const layTrail = (p: Pose, seconds: number) => {
    renderer.trail.clear(p.trailSpeed * seconds);
    const { position: end } = place(p, seconds);
    const steps = Math.ceil(p.trail * 60);
    const points = [];
    let [x, z] = [end[0], end[2]];
    for (let i = 0; i <= steps; i++) {
      const heading = p.yaw - p.orbit - (p.trailTurn * i) / 60;
      const time = seconds - i / 60;
      const floating = within(p.afloat, time) && p.immersion > 0;
      points.push({
        position: [x, end[1] - climbed(p.afloat, seconds) + climbed(p.afloat, time), z] as Vec3,
        right: [Math.cos(heading), 0, Math.sin(heading)] as Vec3,
        load: p.load,
        speed: p.trailSpeed,
        afterburner: p.afterburner,
        jet: p.model === 'jet',
        tip: renderer.tipOf(p.model),
        immersion: floating ? p.immersion : 0,
        pour: within(p.pouring, time) ? p.pour : 0,
        impact: floating ? p.impact * Math.exp((p.afloat[0] - time) / 0.4) : 0,
        scoop: floating ? p.scoop : 0,
      });
      x -= (Math.sin(heading) * p.trailSpeed) / 60;
      z += (Math.cos(heading) * p.trailSpeed) / 60;
    }
    for (const point of points.reverse()) renderer.trail.advance(point, 1 / 60);
  };

  const held: Controls = {
    ...{ pitch: 0, roll: 0, yaw: 0, throttle: 0.5 },
    ...{ afterburner: false, brake: 0, drop: false },
  };
  const sim = {
    /** Moves the running flight, as tools/tour.ts does. The great storm stands at the origin. */
    async visit(at: Vec3, heading: number, changes: Partial<Settings>) {
      await everything();
      Object.assign(settings, changes);
      host.appear(at, heading);
      restart();
      if (settings.weather !== 'tempest') return;
      renderer.tempest.place([0, 0], Math.PI / 2);
    },
    /** GPU time in ms, also per pass, and the internal resolution at this moment. */
    measure: () => ({
      gpu: renderer.recorder.total(),
      resolution: host.resolution().join('×'),
      passes: Object.fromEntries(renderer.recorder.timings),
    }),
    /** Renders a converged still. Unspecified parameters keep their previous value. */
    async shoot(changes: Partial<Pose>, frames = 48) {
      await everything();
      stop();
      document.body.classList.add('bare');
      Object.assign(pose, changes);
      restart();
      if (pose.tempest) {
        renderer.tempest.place([0, 0], Math.PI / 2);
      }
      const { noctilucent, aurora } = pose;
      Object.assign(renderer.rare, { decided: true, noctilucent, aurora });
      for (let i = 0; i < frames; i++) {
        layTrail(pose, (i - frames) / 60);
        frame(pose, (i - frames) / 60);
        if (frames - i === Math.round(pose.strike * 60)) strike(pose);
        if (frames - i === Math.round(pose.meteor * 60)) {
          renderer.meteors.launch(towards(pose.yaw, 0), pose.fireball);
        }
        await new Promise(requestAnimationFrame);
      }
      await device.queue.onSubmittedWorkDone();
      return Object.fromEntries(renderer.recorder.timings);
    },
    /** Begins a scripted flight, whose frames `fly` draws. */
    async begin(start: Partial<Start>) {
      await everything();
      stop();
      document.body.classList.add('bare');
      const { at = [0, 300, 0], heading = 0, pitch = 0, bank = 0, tank = 0 } = start;
      Object.assign(settings, { clock: 'stopped' }, start.settings);
      const attitude = quat.fromAttitude(heading, pitch, -bank);
      const speed = start.speed ?? AIRFRAMES[settings.aircraft].cruise.speed;
      const velocity = vec3.scale(bodyAxes(attitude).forward, speed);
      host.begin({ position: [...at], attitude, velocity, tank });
      host.camera.mode = start.camera ?? 'chase';
      host.camera.resetZoom();
      host.camera.zoomBy(start.zoom ?? 1);
      Object.assign(host.look, { yaw: 0, pitch: 0 }, start.look);
      restart();
    },
    /** Flies on for some seconds with fixed controls, one step per frame drawn, and tells the state. */
    async fly(seconds: number, controls: Partial<Controls> = {}) {
      const { throttle } = held;
      Object.assign(held, { pitch: 0, roll: 0, yaw: 0, brake: 0, drop: false, throttle }, controls);
      let craft: Aircraft | undefined;
      for (let i = 0; i < Math.max(Math.round(seconds * 60), 1); i++) {
        craft = host.fly(1 / 60, held);
        await new Promise(requestAnimationFrame);
      }
      await device.queue.onSubmittedWorkDone();
      if (!craft) return {};
      const { load, immersion, impact, tank, flow, power } = craft;
      const { height: sea, slope } = renderer.probe.sea;
      return { ...instruments(craft), load, immersion, impact, tank, flow, power, sea, slope };
    },
  };
  Object.assign(window, { sim, host });
}
