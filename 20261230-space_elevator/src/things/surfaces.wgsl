// Materials, computed from a place on the piece in metres (u along the grain) and a tone per piece.
// The order is that of MATERIALS in tools/blender/kit.py.

const CERAMIC = 0u; const DARK = 1u; const BRASS = 2u; const TIMBER = 3u; const SMOKED = 4u; const INDIGO = 5u;
const OAT = 6u; const FOIL = 7u; const METAL = 8u; const TREAD = 9u; const RADIATOR = 10u;
const LAMP_SURFACE = 11u; const GASKET = 12u; const PAPER = 13u; const LEAF = 14u; const BERTH = 15u;
const WHITE = 16u; const BEACON = 17u; const GLASS = 18u; const FLOOR_GLASS = 19u; const PORCELAIN = 20u;
const LENS = 21u; const WATER = 22u; const SOIL = 23u; const DECK = 24u; const CELLS = 25u; const VEIL = 26u;
const PANEL = 27u; const PAVING = 28u; const BARK = 29u; const HALL = 30u; const SPOT = 31u; const SKIN = 32u;
const DRAWING = 33u; const CRAYON = 34u; const FOLDED = 35u; const BATTENS = 36u; const WIRE = 37u; const FILAMENT = 38u; const NIGHT = 39u;

fn materialAt(id: u32, uv: vec2f, tone: f32, seed: f32, p: vec3f, local: vec3f, normal: vec3f, inward: vec3f, pixel: f32) -> Surface {
  var s = Surface(vec3f(0.5), 0.5, vec3f(0.04), normal, vec3f(0.0));
  switch id {
    case CERAMIC, WHITE: {
      let cloud = noise2(uv * 2.3, tone * 50.0);
      let fine = noise2(uv * 60.0, tone) * resolved(0.03, pixel);
      s.albedo = vec3f(0.71, 0.69, 0.645) * (0.93 + 0.10 * tone + 0.05 * (cloud - 0.5));
      s.rough = 0.30 + 0.16 * cloud + 0.05 * fine;
      if (id == WHITE) { s.albedo *= vec3f(1.0, 0.985, 0.95); s.rough = 0.62; }
    }
    case PORCELAIN: {
      // Thrown by hand: a milky glaze with iron spots, which ends in a wave above the bare clay of the foot.
      let around = atan2(local.z, local.x);
      let edge = 0.017 + 0.0035 * sin(around * 3.0 + 1.0) + 0.0015 * sin(around * 7.0);
      let glazed = select(1.0, smoothstep(edge - 0.0008, edge + 0.0008, local.y), local.y < 0.09);
      let spots = smoothstep(0.80, 0.90, noise2(uv * 420.0, 3.0)) * smoothstep(0.45, 0.75, noise2(uv * 70.0, 5.0)) * resolved(0.003, pixel);
      let pool = noise2(uv * vec2f(30.0, 9.0), 7.0);
      let glaze = mix(vec3f(0.74, 0.71, 0.63), vec3f(0.62, 0.64, 0.58), pool * 0.6) * (1.0 - 0.75 * spots);
      s.albedo = mix(vec3f(0.27, 0.165, 0.105) * (0.8 + 0.4 * noise2(uv * 300.0, 2.0)), glaze, glazed);
      s.rough = mix(0.8, 0.22 + 0.10 * pool, glazed);
      s.mirror = vec3f(0.035);
    }
    case DARK: {
      s.albedo = vec3f(0.050, 0.051, 0.055) * (0.8 + 0.4 * tone);
      s.rough = 0.42 + 0.2 * noise2(uv * 5.0, tone * 9.0);
    }
    case BRASS: {
      let brushed = noise2(uv * vec2f(12.0, 900.0), tone * 5.0) * resolved(0.002, pixel);
      let age = noise2(local.xz * 3.0 + local.y * 2.0, 3.0);
      s.albedo = vec3f(0.0);
      s.mirror = mix(vec3f(0.80, 0.55, 0.265), vec3f(0.62, 0.40, 0.19), age * 0.6);
      s.rough = 0.24 + 0.10 * age + 0.10 * brushed;
    }
    case TIMBER: {
      let g = grain(uv, tone, pixel);
      s.albedo = mix(vec3f(0.42, 0.250, 0.125), vec3f(0.29, 0.155, 0.068), g.colour) * (0.78 + 0.44 * tone) * (0.86 + 0.28 * g.pore);
      s.rough = 0.40 + 0.16 * g.pore;
    }
    case DECK: {
      // Boards silvered by salt and sun.
      let board = tiled(uv, vec2f(3.2, 0.145), 0.007, pixel);
      let g = grain(uv + board.tone * 9.0, board.tone, pixel);
      let worn = noise2(uv * 0.35, 8.0) * 0.6 + noise2(uv * vec2f(1.5, 5.0), 9.0) * 0.4;
      // Boards of a high tone lie under a roof, oiled.
      let indoors = step(0.85, tone);
      let old = worn * (1.0 - indoors);
      s.albedo = mix(vec3f(0.30, 0.205, 0.125), vec3f(0.36, 0.325, 0.275), old) * (0.68 + 0.5 * board.tone) * (0.82 + 0.3 * g.colour) * (0.9 + 0.2 * g.pore);
      s.albedo *= 1.0 - 0.85 * board.joint;
      s.rough = mix(0.50, 0.52, indoors) + 0.25 * old;
    }
    case PANEL: {
      let plate = cladding(uv, pixel);
      let streak = noise2(uv * vec2f(2.6, 0.22), 5.0) * 0.6 + noise2(uv * 0.6, 6.0) * 0.4;
      s.albedo = vec3f(0.68, 0.66, 0.615) * (0.90 + 0.14 * plate.tone) * (0.88 + 0.17 * streak) * (1.0 - 0.72 * plate.joint);
      s.rough = 0.34 + 0.2 * streak + 0.1 * plate.tone;
    }
    case PAVING: {
      let slab = tiled(uv, vec2f(1.35, 0.60), 0.010, pixel);
      let n = noise2(uv * 2.2 + slab.tone * 20.0, 2.0) * 0.55 + noise2(uv * 38.0, 4.0) * 0.45 * resolved(0.05, pixel) + 0.22 * (1.0 - resolved(0.05, pixel));
      s.albedo = vec3f(0.45, 0.425, 0.385) * (0.70 + 0.32 * n + 0.22 * slab.tone) * (1.0 - 0.7 * slab.joint);
      s.rough = 0.62 + 0.2 * n;
    }
    case BARK: {
      s.albedo = vec3f(0.19, 0.155, 0.115) * (0.7 + 0.5 * noise2(uv * vec2f(8.0, 18.0), 4.0));
      s.rough = 0.9;
    }
    case VEIL: {
      // Blades of a translucent fabric, lit by the lines of light in the ribs.
      s.albedo = vec3f(0.66, 0.61, 0.52);
      s.rough = 0.8;
      let around = fract(atan2(local.z, local.x) / (PI / 8.0) + 1.0);
      let away = min(around, 1.0 - around) * PI / 8.0 * length(local.xz);
      s.glow = LAMP * (0.10 + 0.75 * exp(-away / 0.55)) * (0.55 + 0.6 * exp(-sq((local.y - 40.0) / 34.0)));
    }
    case HALL: {
      // A wall of ceramic with a window for each room, set in a frame of brass.
      let edge = paneEdge(uv);
      let glass = saturate(0.5 - (edge + 0.035) / max(pixel, 1e-3));
      let frame = saturate(0.5 - (edge - 0.055) / max(pixel, 1e-3)) - glass;
      let plate = cladding(uv, pixel);
      s.albedo = vec3f(0.68, 0.66, 0.615) * (0.90 + 0.14 * plate.tone) * (1.0 - 0.72 * plate.joint) * (1.0 - glass - frame) + vec3f(0.012) * glass;
      s.mirror = mix(vec3f(0.04), vec3f(0.62, 0.42, 0.20), frame);
      s.rough = mix(0.38, 0.05, glass);
      s.glow = LAMP * 1.5 * roomBehind(uv, inward, seed, pixel) * glass;
    }
    case SMOKED: {
      let g = grain(uv, tone, pixel);
      s.albedo = vec3f(0.085, 0.046, 0.026) * (0.7 + 0.6 * g.colour) * (0.8 + 0.4 * g.pore);
      s.rough = 0.42 + 0.1 * g.pore;
    }
    case INDIGO, OAT: {
      let thread = sin(uv * 2.0 * PI / 0.0022);
      let weave = 0.5 + 0.5 * thread.x * thread.y * resolved(0.0022, pixel);
      s.albedo = select(vec3f(0.42, 0.355, 0.265), vec3f(0.030, 0.045, 0.095), id == INDIGO) * (0.7 + 0.6 * weave) * (0.85 + 0.3 * tone);
      s.albedo *= 0.88 + 0.24 * noise2(uv * vec2f(300.0, 12.0), tone) * resolved(0.005, pixel) + 0.06;
      s.rough = 0.95;
      s.mirror = vec3f(0.02);
    }
    case FOIL: {
      // Large soft creases and small ones, which turn into roughness where they are too small to see.
      let q = local * 2.2;
      let large = vec3f(noise3(q), noise3(q + 31.0), noise3(q + 67.0)) - 0.5;
      let small = vec3f(noise3(q * 4.0), noise3(q * 4.0 + 31.0), noise3(q * 4.0 + 67.0)) - 0.5;
      let fine = resolved(0.4, pixel);
      s.normal = normalize(normal + large * 0.55 + small * 0.4 * fine);
      s.albedo = vec3f(0.0);
      s.mirror = vec3f(0.86, 0.62, 0.30);
      s.rough = mix(0.42, 0.28, fine);
    }
    case METAL: {
      s.albedo = vec3f(0.0);
      s.mirror = vec3f(0.50, 0.50, 0.51) * (0.75 + 0.4 * tone);
      s.rough = 0.34 + 0.14 * noise2(uv * vec2f(4.0, 60.0), tone * 3.0);
    }
    case WIRE: { s.albedo = vec3f(0.10); s.mirror = vec3f(0.52); s.rough = wireRoughness(0.42, tone); }
    case TREAD: {
      let groove = smoothstep(0.35, 0.5, abs(fract(uv.x * 40.0) - 0.5)) * resolved(0.025, pixel);
      s.albedo = vec3f(0.028) * (1.0 - 0.6 * groove);
      s.rough = 0.66;
    }
    case RADIATOR: {
      // Thin pipes between two skins. Every sixth is a vein, and the fields between those have aged differently.
      let vein = uv.y / 3.3;
      let field = hash21(vec2f(floor(vein), 3.0));
      let pipe = abs(fract(uv.y / 0.275) - 0.5) * 2.0;
      let rib = line((abs(fract(vein) - 0.5) - 0.5) * 3.3, 0.13, pixel);
      s.albedo = vec3f(0.60, 0.585, 0.54) * (0.88 + 0.20 * mix(0.5, field, resolved(6.0, pixel))) * (1.0 - 0.35 * smoothstep(0.55, 0.95, pipe) * resolved(0.275, pixel));
      s.albedo = mix(s.albedo, vec3f(0.10), rib);
      s.mirror = mix(vec3f(0.10), vec3f(0.80, 0.58, 0.32), rib);
      s.rough = 0.36;
    }
    case LAMP_SURFACE, FILAMENT: { s.albedo = vec3f(0.3); s.glow = LAMP * 14.0; }
    case DRAWING: { s.albedo = childsDrawing(uv) * 1.08; s.rough = 0.62; }
    case BATTENS: {
      // Upright strips of timber, 7 cm apart: u runs upwards.
      let strip = uv.y / 0.07;
      let own = hash21(vec2f(floor(strip), 5.0));
      let x = abs(fract(strip) - 0.5) * 2.0;
      let g = grain(uv + own * 9.0, own, pixel);
      let gap = mix(0.30, smoothstep(0.62, 0.72, x), resolved(0.07, pixel));
      s.albedo = mix(vec3f(0.42, 0.250, 0.125), vec3f(0.29, 0.155, 0.068), g.colour) * mix(1.0, 0.70 + 0.6 * own, resolved(0.14, pixel)) * (1.0 - 0.93 * gap);
      s.rough = 0.45 + 0.4 * gap;
      s.mirror = vec3f(0.04) * (1.0 - gap);
    }
    case FOLDED: {
      // Paper for folding, printed on one side in a pattern of waves.
      let q = uv / 0.016;
      let row = floor(q.y);
      let c = vec2f(fract(q.x + 0.5 * (row - 2.0 * floor(row * 0.5))) - 0.5, fract(q.y));
      let wave = smoothstep(0.75, 0.95, abs(fract(length(c) * 3.0) - 0.5) * 2.0) * resolved(0.012, pixel);
      let dye = select(select(vec3f(0.62, 0.16, 0.10), vec3f(0.10, 0.17, 0.34), tone > 0.3), vec3f(0.60, 0.42, 0.12), tone > 0.7);
      s.albedo = mix(dye, vec3f(0.78, 0.73, 0.64), 0.15 + 0.75 * wave);
      s.rough = 0.85;
    }
    case CRAYON: {
      s.albedo = select(select(vec3f(0.55, 0.26, 0.04), vec3f(0.05, 0.10, 0.42), tone > 0.3), vec3f(0.50, 0.05, 0.04), tone > 0.7);
      s.rough = 0.45;
    }
    case SKIN: { s.albedo = vec3f(0.33, 0.19, 0.125) * (0.55 + 0.8 * tone); s.rough = 0.55; }
    case SPOT: { s.albedo = vec3f(0.3); s.glow = LAMP * 22.0; }
    case GASKET: { s.albedo = vec3f(0.012); s.rough = 0.6; }
    case PAPER: {
      let fibres = noise2(uv * vec2f(30.0, 200.0), 1.0) * 0.5 + noise2(uv * vec2f(220.0, 40.0), 2.0) * 0.5;
      s.albedo = vec3f(0.74, 0.68, 0.56);
      s.rough = 0.9;
      // Brightest around the flame behind it.
      s.glow = LAMP * 2.2 * (0.80 + 0.3 * exp(-sq((uv.x - 0.12) / 0.12))) * mix(1.0, 0.75 + 0.5 * fibres, resolved(0.02, pixel));
    }
    case LEAF: { s.albedo = mix(vec3f(0.024, 0.056, 0.024), vec3f(0.085, 0.125, 0.024), tone); s.rough = 0.55; }
    case SOIL: { s.albedo = vec3f(0.05, 0.036, 0.025); s.rough = 0.95; }
    case WATER: { s.albedo = vec3f(0.026, 0.011, 0.004); s.rough = 0.07; }
    case BERTH: {
      // A small cabin behind the slit: a lit wall, a curtain that is drawn or not, some asleep.
      let q = uv - 5.0;
      let sleeper = hash21(vec2f(seed, 3.7));
      let curtain = smoothstep(0.02, -0.02, abs(q.x) - 0.75 * fract(sleeper * 7.0));
      let folds = 0.75 + 0.25 * sin(q.x * 90.0 + sin(q.x * 23.0) * 2.0) * resolved(0.07, pixel);
      let inside = mix(vec3f(0.9, 0.55, 0.3) * exp(-sq((q.x - 0.4 + sleeper) * 1.7)) * (0.6 + 1.6 * saturate(q.y + 0.2)), vec3f(0.65, 0.42, 0.24) * folds, curtain);
      s.albedo = vec3f(0.03);
      s.rough = 0.08;
      s.glow = LAMP * inside * select(1.5, 0.12, sleeper < 0.38);
    }
    case BEACON: {
      let phase = fract(frame.time / 2.4 + tone * 0.13);
      let flash = exp(-sq((phase - 0.1) / 0.018)) + exp(-sq((phase - 0.2) / 0.018));
      let steady = select(vec3f(0.05, 1.0, 0.35), vec3f(1.0, 0.03, 0.015), tone < 0.3);
      s.albedo = vec3f(0.2);
      s.rough = 0.15;
      s.glow = select(steady * 9.0, vec3f(1.0, 0.95, 0.85) * flash * 60.0, abs(tone - 0.5) < 0.2);
    }
    case LENS: { s.albedo = vec3f(0.05); s.rough = 0.08; s.glow = vec3f(1.0, 0.86, 0.66) * 5.0; }
    case CELLS: {
      let cell = abs(fract(uv / 0.16) - 0.5) * 2.0;
      let line = smoothstep(0.93, 0.99, max(cell.x, cell.y)) * resolved(0.16, pixel);
      s.albedo = mix(vec3f(0.006, 0.009, 0.028), vec3f(0.25), line);
      s.mirror = vec3f(0.045, 0.05, 0.075);
      s.rough = 0.16;
    }
    default: {}
  }
  return s;
}

/// The same for an image in the water, where boards and tiles cannot be told apart: a mean colour, unless light comes
/// through windows or cloth.
fn materialInWater(id: u32, uv: vec2f, tone: f32, seed: f32, p: vec3f, local: vec3f, normal: vec3f, inward: vec3f, pixel: f32) -> Surface {
  var s = Surface(vec3f(0.05), 0.6, vec3f(0.04), normal, vec3f(0.0));
  switch id {
    case CERAMIC, WHITE, PANEL, PORCELAIN: { s.albedo = vec3f(0.64, 0.62, 0.575); }
    case PAVING: { s.albedo = vec3f(0.40, 0.375, 0.34); }
    case DECK: { s.albedo = vec3f(0.23, 0.18, 0.13); }
    case TIMBER, BATTENS: { s.albedo = vec3f(0.33, 0.19, 0.09) * (0.78 + 0.44 * tone); }
    case BRASS, METAL, WIRE: { s.albedo = vec3f(0.0); s.mirror = vec3f(0.60, 0.48, 0.32); }
    case OAT: { s.albedo = vec3f(0.42, 0.355, 0.265); }
    case LEAF: { s.albedo = vec3f(0.055, 0.09, 0.024); }
    case LAMP_SURFACE, FILAMENT, HALL, VEIL, PAPER, BEACON, SPOT: { return materialAt(id, uv, tone, seed, p, local, normal, inward, pixel); }
    default: {}
  }
  return s;
}
