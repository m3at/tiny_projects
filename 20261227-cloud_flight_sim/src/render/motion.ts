import type { Prop } from './settlement.ts';

/** Something that goes around an ellipse without end. */
export type Voyage = Omit<Prop, 'x' | 'y' | 'z'> & {
  centre: [number, number];
  /** Half axes in metres, the first along `bearing`. */
  size: [number, number];
  bearing: number;
  /** In m/s; negative goes round the other way. */
  speed: number;
};

/** The point `distance` metres from another in a compass direction. */
export const towards = (from: { x: number; z: number }, bearing: number, distance: number) =>
  [from.x + Math.sin(bearing) * distance, from.z - Math.cos(bearing) * distance] as [
    number,
    number,
  ];

/** World position and compass heading at a time in seconds. */
export function voyageAt({ centre, size: [a, b], bearing, speed, random }: Voyage, time: number) {
  // Close enough to an even speed on ellipses this round.
  const angle = random * 40 + (time * speed) / Math.sqrt((a * a + b * b) / 2);
  const [p, q] = [a * Math.cos(angle), b * Math.sin(angle)];
  const [dp, dq] = [
    -a * Math.sin(angle) * Math.sign(speed),
    b * Math.cos(angle) * Math.sign(speed),
  ];
  const [sin, cos] = [Math.sin(bearing), Math.cos(bearing)];
  return {
    x: centre[0] + sin * p + cos * q,
    z: centre[1] - cos * p + sin * q,
    heading: Math.atan2(sin * dp + cos * dq, cos * dp - sin * dq),
  };
}
