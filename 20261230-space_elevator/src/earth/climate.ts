/**
 * What the ground looks like from above in March, on a grid of 5 degrees from 20° W to 165° E and 75° N to 40° S.
 * Sea is left out, and takes on what is next to it. `climateAt` in ground_bake.wgsl has the same corner and step.
 */
const ROWS = [
  //20W  0    20E  40   60   80   100  120  140  160
  '......TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT', // 75 N
  '......TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT', // 70
  'T....ttttttttttttttttttttttttttttttTTT', // 65
  '..fff.ttttttttttttttttttttttttttttttTT', // 60
  '..fff.ccccfkkttttkkkkkttttttttttttttt.', // 55
  '..cfcccccuuukkkksskksstsssskfftttt..tt', // 50
  '..mcfcfcfcuu.mssggggssgggggssfccftt...', // 45
  '..ssm.mmmssssbs.gggsbssddggggscffctf..', // 40
  '..msmsm...m.srrrrrrrbsbbbbbbsscccffff.', // 35
  '..srdddrdddrrrrrrrrsccbbbbbffcffcff...', // 30
  '.rdddrddrdddrddddrrrdvcccwFwwwwww.....', // 25
  '.ddddrdddrdddrdddd..vvvwww.wwFww......', // 20
  '.sssssssssssrrrr....vvww.vwwwwwwF.....', // 15
  'vvvvvvvvvvvwwsss....wwww.wwwwwwwFF....', // 10
  '..FFFFFwwwwwwsss.....Fw.FFFFFFFFFF....', // 5
  '....FFFFFFwwws..........FFFFFFFFFFFFF.', // 0
  '......wFFFwvv...........FFFFFFFFFFFFF.', // 5 S
  '......wwwwwww............wwwwwwwwFwFF.', // 10
  '......swwwwwwwF.............vvvvvvwF..', // 15
  '......dsvvwwwvF............aaaaavvvww.', // 20
  '......ddssswwvw...........aaaaaaaasvw.', // 25
  '.......rsssww.............vsaaaassvww.', // 30
  '.......mmmm...............mmmm.mmmvff.', // 35
  '..................................fff.', // 40
] as const;

/** Reflectance (linear), and how much grows there. */
const GROUND: Record<string, readonly [r: number, g: number, b: number, green: number]> = {
  d: [0.4, 0.285, 0.175, 0],
  r: [0.27, 0.2, 0.135, 0],
  g: [0.25, 0.205, 0.15, 0.05],
  s: [0.185, 0.15, 0.095, 0.2],
  v: [0.125, 0.105, 0.058, 0.45],
  w: [0.06, 0.068, 0.031, 0.75],
  F: [0.02, 0.038, 0.013, 1],
  c: [0.075, 0.08, 0.038, 0.6],
  u: [0.07, 0.06, 0.04, 0.3],
  f: [0.045, 0.047, 0.026, 0.8],
  m: [0.085, 0.083, 0.045, 0.5],
  k: [0.33, 0.33, 0.33, 0.1],
  t: [0.16, 0.175, 0.19, 0.5],
  T: [0.62, 0.66, 0.7, 0],
  a: [0.24, 0.13, 0.075, 0.1],
  b: [0.21, 0.175, 0.13, 0.05],
};

/** The grid as an image of square roots, with the sea filled in from its neighbours. */
export function climateImage() {
  const height = ROWS.length;
  const width = ROWS[0].length;
  const cells: (readonly number[] | undefined)[] = ROWS.flatMap((row, y) => {
    if (row.length !== width) throw new Error(`row ${y} of the climate has ${row.length} cells`);
    return [...row].map((letter) => GROUND[letter]);
  });
  while (cells.includes(undefined)) {
    const before = [...cells];
    before.forEach((cell, i) => {
      if (cell) return;
      const near = [
        i % width ? i - 1 : -1,
        (i + 1) % width ? i + 1 : -1,
        i - width,
        i + width,
      ].flatMap((j) => [before[j]].filter((c) => c !== undefined));
      if (near.length === 0) return;
      cells[i] = [0, 1, 2, 3].map(
        (k) => near.reduce((sum, c) => sum + (c[k] as number), 0) / near.length,
      );
    });
  }
  // A square root keeps steps in the dark small.
  const texels = Uint8Array.from(cells.flat() as number[], (x) => Math.round(Math.sqrt(x) * 255));
  return { width, height, texels };
}
