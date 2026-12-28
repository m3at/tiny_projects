// Columns of the clipmap scheduled for an update. All bricks in one dispatch share a level.

struct Brick {
  coord: vec2i,
  level: u32,
}

@group(0) @binding(35) var<storage, read> bricks: array<Brick>;
