import { expect, test } from 'vitest';
import * as vec3 from '../linear/vec3.ts';
import { AIRFRAMES, MODELS } from '../sim/airframe.ts';
import { bodyAxes, createAircraft, stepFlight } from '../sim/flight.ts';
import { CameraRig } from './camera.ts';

test.each(MODELS)('the tail of the %s stays in view in a hard pull with the airbrake', (model) => {
  const airframe = AIRFRAMES[model];
  const craft = createAircraft([0, 1500, 0], 0, airframe.cruise);
  const camera = new CameraRig();
  const tail = Math.max(...airframe.surfaces.map(({ at }) => at[2]));
  const controls = { pitch: 1, roll: 0, yaw: 0, throttle: 0, afterburner: false, drop: false };
  const air = { turbulence: 0, updraught: 0, ground: 0, rise: -100, detour: -100 };
  let lowest = 0;
  for (let i = 0; i < 240; i++) {
    stepFlight(craft, airframe, { ...controls, brake: 1 }, 1 / 60, { assist: true, ...air });
    const view = camera.update(craft, model, { yaw: 0, pitch: 0 }, 0, 1 / 60);
    const { forward } = bodyAxes(craft.attitude);
    const at = vec3.subtract(vec3.addScaled(craft.position, forward, -tail), view.position);
    const edge = vec3.dot(at, view.forward) * Math.tan(view.fov / 2);
    lowest = Math.min(lowest, vec3.dot(at, view.up) / edge);
  }
  expect(lowest).toBeGreaterThan(-1);
});
