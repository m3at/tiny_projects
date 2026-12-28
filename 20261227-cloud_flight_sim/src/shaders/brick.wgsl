// Columns of the clipmap scheduled for an update. A dispatch may hold bricks of several levels.

struct Brick {
  coord: vec2i,
  level: u32,
}

var<storage, read> bricks: array<Brick>;
