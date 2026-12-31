import { add, type Vec3 } from '../linear/vec3.ts';
import { clamp, smoothstep } from '../math.ts';
import { GEO_ALTITUDE } from '../sim/earth.ts';
import type { World } from '../world.ts';
import type { Sailing } from './fleet.ts';
import { between, type Matrix, multiply, posed, turn } from './matrix.ts';
import type { Mesh } from './meshes.ts';
import { shipAt } from './passing.ts';
import { aboveSea, onRibbon, type Placer } from './placer.ts';
import { COUNTERWEIGHT, CRADLE, THING } from './places.ts';

const names = (list: string) => new Set(list.split(' '));
/** Parts of the port that do not show from kilometres away. */
const SMALL = names(
  'beds dhonis woman man child sitter walker lampman bicycles goods kiosks telescopes pots globes',
);
/** Metres beyond which a boat at sea is but a point of light. */
const BOAT_SEEN = 3000;
const DRAUGHT = 0.25;
const distanceTo = (a: Readonly<Vec3>, b: Readonly<Vec3>) =>
  Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
/** What the water mirrors, seen from the port, from the sea around it, and from above. */
const MIRRORED = names('island tower bridges dhonis ferry walker lampman');
const MIRRORED_OUTSIDE = names('ring island tower dhonis');
const MIRRORED_ABOVE = names('tower island');
/** A climber that carries freight, or none at all any more. */
const FREIGHTER = names('traction drums hinges fins freight');
/** What a child makes on the way, and from which height on it is there. */
const MADE = /^(drawing|crayon|crane|thread)/;
const MADE_FROM = 1.2e6;
/** Days between which the child is at the glass, in the first night. */
const WATCHING = { from: 0.88, to: 1.02 };
/**
 * It looks at the lights of India until a shooting star falls on day 0.954, turns its head to that, and some seconds
 * later a share of the way back. `star` and `back` are days between which it turns, `rest` and `turn` are radians.
 */
const GLANCE = {
  star: [0.9541, 0.9553],
  back: [0.9613, 0.972],
  rest: 0.55,
  turn: 0.6,
  share: 0.6,
} as const;
/** Metres beyond which a stand-in is enough for the lounge. */
const ROOM_SEEN = 70;
/** Radians by which the arms of the station swing in, over so many metres before the climber comes to rest. */
const ARM = { swing: 0.42, over: 4 };
/**
 * Radians per second at which the station's ring turns: once in 105 s. On its floor, 106 m from the axis, that feels
 * like 4% of the weight on Earth, enough for tea to stay in its cup.
 */
const SPIN = 0.06;
/** The hoop inside the ring turns the other way, a whole number of times faster. */
const HOOP = 3;
export const ringAngle = (time: number) => (time * SPIN) % (2 * Math.PI);
/**
 * Where loose things float without weight, in the lounge: `at`, and how it is turned about y, x and z, both when the
 * drift is half way. `to` and `turning` say how far the drift takes it from there. What a child made hangs over the
 * window in the floor towards the east, seen by eyes 1.6 m above it. All else keeps out of that view.
 */
type Afloat = { at: Vec3; turned: Vec3; to?: Vec3; turning?: Vec3 };
const AFLOAT: Record<string, Afloat[]> = {
  drawing: [
    {
      at: [4.26, 1.07, -0.01],
      turned: [0.06, 0.16, 0.1],
      to: [0.1, -0.02, -0.03],
      turning: [0.3, 0.2, -0.35],
    },
  ],
  craneFree: [
    {
      at: [4.455, 0.98, 0.05],
      turned: [2.7, 0.45, 0.15],
      to: [0.14, 0.04, 0.05],
      turning: [0.9, 0.3, 0.2],
    },
  ],
  crayon2: [
    {
      at: [4.09, 1.0, 0.135],
      turned: [0.6, 0.1, 0.3],
      to: [-0.05, 0.05, -0.02],
      turning: [-0.9, 0.1, 0.5],
    },
  ],
  cups: [
    {
      at: [4.62, 0.62, -0.24],
      turned: [0, 0.5, -0.4],
      to: [0.04, 0, 0.05],
      turning: [0.4, 0.5, 0.2],
    },
    { at: [2.2, 0.95, -2.95], turned: [0.4, 0.5, 0.3], turning: [0.5, 0.4, 0.2] },
  ],
  crayon0: [{ at: [5.0, 1.3, -1.0], turned: [0.4, 0.3, 0.5], turning: [0.5, 0.4, 0.2] }],
  crayon1: [{ at: [4.7, 1.45, -1.2], turned: [1.4, 0.2, 0.3], turning: [0.5, 0.4, 0.2] }],
  notebook: [{ at: [5.0, 1.12, -1.25], turned: [1.2, 0.3, 0.4], turning: [0.3, 0.3, 0.2] }],
  pen: [{ at: [4.85, 1.4, -1.45], turned: [2, 0.2, 0.4], turning: [0.6, 0.2, 0.2] }],
  teapot: [{ at: [1.8, 0.8, -3.3], turned: [1, 0.3, 0.3], turning: [0.3, 0.3, 0.2] }],
  book: [{ at: [3.3, 0.95, 1.5], turned: [0.5, 0.4, 0.3], turning: [0.3, 0.3, 0.2] }],
  throw: [{ at: [2.59, 0.78, -1.55], turned: [0.5, 0.12, 0.15] }],
  slippers: [
    { at: [3.7, 0.42, 1.55], turned: [1, 0.4, 0.5], turning: [0.4, 0.4, 0.2] },
    { at: [3.1, 0.62, 2.0], turned: [2, 0.8, 0.2], turning: [0.4, 0.3, 0.4] },
  ],
};
/** The day around noon on which the drift is half way, and how many radians of its slow swing a day has. */
const DRIFT = { day: 7.515, pace: 25 };
/** Felt weight in m/s² with which things begin to come off, and without which they are free. */
const LIGHT = { from: 0.03, to: 0.008 };

/** How parts of the lounge move by themselves. */
function moving(world: World, mesh: Mesh, seed: number) {
  const { time, days, swing } = world;
  if (mesh.motion === 'pendulum') return (m: Matrix) => multiply(m, turn(0, swing));
  if (mesh.motion === 'breath') {
    const lean = 0.005 * Math.sin(time * 1.31);
    return (m: Matrix) => multiply(m, turn(2, lean));
  }
  if (mesh.motion === 'glance') {
    const { star, back, rest, turn: most, share } = GLANCE;
    const turned = smoothstep(...star, days) - share * smoothstep(...back, days);
    const yaw = rest - most * turned + 0.04 * Math.sin(time * 0.31);
    return (m: Matrix) => multiply(m, turn(1, yaw));
  }
  if (mesh.motion === 'crane') {
    // In the breath of the ventilation.
    const t = time * 0.17 + seed * 2.1;
    const angle = 0.5 * Math.sin(t) + 0.25 * Math.sin(t * 2.3 + 1);
    return (m: Matrix) => multiply(m, turn(1, angle));
  }
  const free = afloat(world, mesh);
  if (free === 0) return undefined;
  const drift = Math.sin((days - DRIFT.day) * DRIFT.pace);
  return (m: Matrix, i: number) => {
    const goal = AFLOAT[mesh.name]?.[i];
    if (!goal) return m;
    const { at, turned, to = [0, 0, 0], turning = [0, 0, 0] } = goal;
    // Every breath of air moves it a little.
    const breath = (k: number) => Math.sin(time * (0.13 + 0.03 * k) + seed * 1.7 + i + k * 2);
    const place = at.map((x, k) => x + to[k as 0] * drift + 0.004 * breath(k)) as Vec3;
    const turns = turned.map((x, k) => x + turning[k as 0] * drift + 0.03 * breath(k + 3)) as Vec3;
    return between(m, posed(place, turns), free);
  };
}

/** From 0 for what lies where it was put to 1 for what floats, as every touch moves it. */
const afloat = ({ weight }: World, mesh: Mesh) =>
  mesh.motion === 'float' ? 1 - smoothstep(LIGHT.to, LIGHT.from, Math.abs(weight)) : 0;

/** How much of the child's breath is on the glass: it comes with each breath, and goes slowly. */
export function breath({ days, time }: World) {
  if (days < WATCHING.from || days > WATCHING.to) return 0;
  const since = (time / 4.8) % 1;
  return smoothstep(0, 0.2, since) * (1 - smoothstep(0.25, 1, since));
}

/** `rolled` is how far the drums that drive it have turned, in radians. */
export function placeClimber(place: Placer, meshes: Mesh[], world: World, rolled: number) {
  const { view, days, climber, inside } = world;
  const at = onRibbon(view, climber);
  const away = Math.hypot(...at);
  const overWater = climber < 250 && aboveSea(view) > 0.3;
  // Those on either side of the ribbon turn against each other.
  const roll = (m: Matrix) => multiply(m, turn(2, m[9] > 0 ? rolled : -rolled));
  for (const [i, mesh] of meshes.entries()) {
    if (mesh.asset !== 'climber' || mesh.layer === 'freight') continue;
    const inRoom = mesh.layer === 'room';
    if (inRoom && away > ROOM_SEEN !== (mesh.name === 'afar')) continue;
    if (MADE.test(mesh.name) && climber < MADE_FROM) continue;
    if (mesh.name.startsWith('watcher') && (days < WATCHING.from || days > WATCHING.to)) continue;
    const pose = mesh.motion === 'drum' ? roll : moving(world, mesh, i);
    // A thread is much thinner than a pixel of the shadow map, and would leave dots.
    const casts = !(inside && mesh.layer === 'traction') && !mesh.name.startsWith('thread');
    place.add(mesh, { at, thing: THING.climber, pose, casts, afloat: afloat(world, mesh) });
    if (overWater && !inRoom && mesh.layer !== 'glass') {
      place.add(mesh, { at, thing: THING.climber, pose, casts: false, mirrored: true });
    }
  }
}

export function placeFreighter(place: Placer, meshes: Mesh[], world: World, height: number) {
  const at = onRibbon(world.view, height);
  for (const mesh of meshes) {
    if (FREIGHTER.has(mesh.name)) place.add(mesh, { at, thing: THING.freight, casts: false });
  }
}

export function placePort(
  place: Placer,
  meshes: Mesh[],
  { view, time }: World,
  boats: readonly Sailing[],
) {
  const { eye } = view;
  const at = onRibbon(view, 0);
  const away = Math.hypot(...eye);
  // Seen from high up, images in the water are faint and small.
  const images = eye[1] < 700 && aboveSea(view) > 0.3 && away < 6000;
  const mirrored = eye[1] > 40 ? MIRRORED_ABOVE : away > 200 ? MIRRORED_OUTSIDE : MIRRORED;
  for (const mesh of meshes) {
    if (mesh.asset !== 'port' || (away > 9000 && SMALL.has(mesh.name))) continue;
    if (mesh.name === 'fisher') {
      for (const [i, { at: boat, bearing }] of boats.entries()) {
        if (distanceTo(eye, boat) > BOAT_SEEN) continue;
        // They nod and roll in the swell.
        const heel = multiply(
          turn(0, 0.05 * Math.sin(time * 1.1 + i * 2.3)),
          turn(2, 0.03 * Math.sin(time * 0.83 + i * 1.7)),
        );
        const [a, b, c, d, e, f, g, h, k] = multiply(turn(1, Math.PI / 2 - bearing), heel);
        // Laden, they lie deeper than they were modelled.
        const [x, y, z] = [boat[0], boat[1] - DRAUGHT, boat[2]];
        const pose = (): Matrix => [a, b, c, d, e, f, g, h, k, x, y, z];
        place.add(mesh, { at, thing: THING.port, pose, casts: false });
        if (images && distanceTo(eye, boat) < 900) {
          place.add(mesh, { at, thing: THING.port, pose, casts: false, mirrored: true });
        }
      }
      continue;
    }
    place.add(mesh, { at, thing: THING.port });
    if (images && mirrored.has(mesh.name)) {
      place.add(mesh, { at, thing: THING.port, casts: false, mirrored: true });
    }
  }
}

export function placeStation(place: Placer, meshes: Mesh[], { view, time, climber }: World) {
  const at = onRibbon(view, GEO_ALTITUDE);
  const spun = turn(1, ringAngle(time));
  const spin = (m: Matrix) => multiply(spun, m);
  const against = turn(1, -HOOP * ringAngle(time));
  const counter = (m: Matrix) => multiply(against, m);
  const out = turn(2, -ARM.swing * clamp((GEO_ALTITUDE - climber) / ARM.over, 0, 1));
  const swing = (m: Matrix) => multiply(m, out);
  for (const mesh of meshes) {
    if (mesh.asset !== 'station') continue;
    const pose = { spin, counter, arm: swing }[mesh.motion];
    // At the grazing angle at which the sun meets them, radiators would only shade themselves.
    place.add(mesh, { at, thing: THING.station, pose, casts: mesh.name !== 'radiators' });
  }
}

/** Where ships are let go. */
export function placeCradle(place: Placer, meshes: Mesh[], { view, time }: World) {
  const at = onRibbon(view, CRADLE);
  const ship = add(at, shipAt(time).at);
  for (const mesh of meshes) {
    if (mesh.name === 'cradle') place.add(mesh, { at, thing: THING.cradle });
    if (mesh.name === 'ship') place.add(mesh, { at: ship, thing: THING.cradle });
  }
}

/**
 * What holds the ribbon taut: the climbers that built it. They were not worth bringing back, and out here they pull
 * outwards. With them there is a room for whoever comes this far, which stands on its head, as weight does.
 */
export function placeEnd(place: Placer, meshes: Mesh[], { view }: World) {
  const at = onRibbon(view, COUNTERWEIGHT);
  for (const mesh of meshes) {
    if (/^(harness|pavilion)/.test(mesh.name)) place.add(mesh, { at, thing: THING.end });
    if (!FREIGHTER.has(mesh.name)) continue;
    for (let i = 0; i < 6; i++) {
      const a = ((i + 0.5) * Math.PI) / 3;
      const lean: Vec3 = [Math.cos(a) * 9.4, -4 + 3.1 * ((i * 2.6) % 2), Math.sin(a) * 9.4];
      place.add(mesh, { at: add(at, lean), thing: THING.end });
    }
  }
}
