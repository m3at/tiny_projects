import { clamp, smoothstep } from '../math.ts';
import { altitudeAt } from '../sim/climb.ts';
import type { View } from '../world.ts';
import { LENGTH, SHOTS, type Shot } from './shots.ts';

/** What the film shows at a moment. */
export type Picture = {
  shot: Shot;
  index: number;
  view: View;
  days: number;
  climber: number;
  /** Seconds since the shot began. */
  since: number;
  /** Share of what was shown before the cut that still shows, and the seconds since. */
  held: number;
  shown: number;
  bias: number;
  /** The exposure as a power of two, where the film does not leave it to the meter. */
  stops?: number;
};

const starts = SHOTS.map((_, i) =>
  SHOTS.slice(0, i).reduce((sum, { seconds }) => sum + seconds, 0),
);

export const startOf = (index: number) => starts[clamp(index, 0, SHOTS.length - 1)] as number;

export function indexAt(time: number) {
  const after = starts.findIndex((start) => start > time);
  return after < 0 ? SHOTS.length - 1 : Math.max(after - 1, 0);
}

export function pictureAt(time: number): Picture {
  const clamped = clamp(time, 0, LENGTH);
  const index = indexAt(clamped);
  const shot = SHOTS[index] as Shot;
  const since = clamped - startOf(index);
  const t = clamp(since / shot.seconds);
  const days =
    typeof shot.days === 'function'
      ? shot.days(t)
      : shot.days[0] + (shot.days[1] - shot.days[0]) * t;
  const climber = altitudeAt(days);
  const moment = { t, seconds: since, days, climber };
  const dissolve = shot.dissolve ?? 0;
  return {
    shot,
    index,
    view: shot.view(moment),
    days,
    climber,
    since,
    held: dissolve ? 1 - smoothstep(0, dissolve, since) : 0,
    shown: since,
    bias: typeof shot.bias === 'function' ? shot.bias(t) : (shot.bias ?? 0),
    stops: shot.stops?.(t),
  };
}
