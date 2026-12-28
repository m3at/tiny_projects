type Binding = [inputs: string, action: string];

/** What the on-screen hints and the menu say, per device. The first three are the essentials. */
export const BINDINGS: Record<'keyboard' | 'gamepad', Binding[]> = {
  keyboard: [
    ['W S', 'dive, climb'],
    ['A D', 'roll'],
    ['Shift, Space', 'faster, slower'],
    ['Q E', 'rudder'],
    ['Shift twice', 'afterburner'],
    ['G', 'drop water'],
    ['F', 'aircraft'],
    ['Comma, Period', 'earlier, later'],
    ['X', 'assist'],
    ['1 2 3 4 5', 'weather'],
    ['C', 'camera'],
    ['Drag, wheel', 'look around, zoom'],
    ['P', 'pause'],
    ['B', 'look back'],
    ['H', 'hide all'],
  ],
  gamepad: [
    ['Left stick', 'fly'],
    ['LT RT', 'rudder'],
    ['LB RB', 'slower, faster'],
    ['A', 'assist'],
    ['RB twice', 'afterburner'],
    ['Press left stick', 'drop water'],
    ['X', 'aircraft'],
    ['Right stick', 'look, press to reset'],
    ['Y', 'camera'],
    ['D-pad', 'glance, zoom'],
    ['View', 'pause'],
    ['B', 'look back'],
  ],
};
