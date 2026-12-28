// The paint and the materials of the small amphibian: white over a deep teal that follows the water, with a line of
// apricot between them. Its skin is moulded, so it has no rivets and few seams.

const TEAL = vec3f(0.003, 0.052, 0.08);
const APRICOT = vec3f(0.62, 0.17, 0.02);
const SMOKED = vec3f(0.012, 0.015, 0.017);

/// Height of the edge between both colours along the hull and the sponsons, which climbs the tail boom.
fn seaplaneLine(z: f32) -> f32 { return -0.675 - 0.071 * z - 0.017 * z * z + 0.38 * sq(max(z - 1.0, 0.0)); }

fn seaplaneLivery(p: vec3f, uv: vec2f, top: bool, wing: bool, fin: bool) -> Livery {
  let s = abs(p.x);
  let above = p.y - seaplaneLine(p.z);
  var body = mix(WHITE, TEAL, edge(-above));
  // The line fades out where the sponsons leave the hull, and grows again along the boom.
  body = mix(body, APRICOT, line(above - 0.045, 0.013 * max(falloff(-2.05, -1.78, p.z), smoothstep(0.95, 1.5, p.z))) * step(s, 0.7));
  // Lenses of the headlights, slanted like the foot of the windscreen.
  let lens = (p.z + 2.42) / 0.34;
  let slant = p.y + 0.385 + 0.5 * sq(max(-2.3 - p.z, 0.0));
  body = mix(body, SMOKED, edge(0.027 * (1.0 - lens * lens) - abs(slant)) * step(0.1, s));
  // The step beside the door, with a rough surface.
  let walk = edge(-pane(vec2f(s - 0.86 - 0.1 * p.z, p.z + 0.35), vec2f(0.13, 0.5), 0.06)) * f32(top) * step(0.66, s);
  body = mix(body, vec3f(0.05), walk);
  // Where the air that cools the motor leaves, and below the lip of its intake.
  body = mix(body, SMOKED, edge(-pane(vec2f(p.z - 0.36 - 0.3 * (p.y - 0.5), abs(p.y - 0.49) - 0.022), vec2f(0.13, 0.009), 0.009)) * step(0.2, s));
  body = mix(body, SMOKED, step(s, 0.29) * step(p.y, 0.6) * edge(p.y - 0.3) * step(p.z, -0.05));

  // The tail is a wave, with the sun going down behind it.
  let along = saturate((p.z - 2.35) / 1.55);
  let wave = p.y + 0.24 - 0.62 * along * sqrt(along);
  let sun = edge(0.2 - length(vec2f(p.z - 3.32, p.y - 0.21)));
  let ripple = 1.0 - line(nearest(wave, 0.055), 0.006) * step(0.0, wave) * step(wave, 0.12);
  var fins = mix(mix(WHITE, APRICOT, sun * ripple), TEAL, edge(-wave));
  fins = mix(fins, TEAL, edge(p.y - 0.78));

  // The same curve sweeps across the wingtips and those of the tail.
  let tail = p.z > 2.5;
  let tip = uv.y - select(3.75, 1.12, tail) - select(0.95, 0.4, tail) * uv.x * uv.x;
  // To be read from above on the right wing, and from below on the left one.
  let across = select(-p.x, p.x, top) - 1.3;
  let name = lettering(vec2f(across, -p.z - 0.1) / 0.5, vec4i(0, 3, 2, 3), 1) * step(abs(across - 0.7), 1.1) * f32(!tail);
  let ribbon = line(tip + select(0.16, 0.09, tail), select(0.035, 0.022, tail));
  var wings = mix(mix(WHITE, APRICOT, edge(tip)), TEAL, max(name, ribbon));

  // The canopy stands in a dark frame, below a roof whose middle leads into the cooling intake.
  let sill = mix(-0.285, -0.03, saturate((p.z + 0.85) / 0.57));
  let front = p.z + 0.9 + 1.55 * pow(max(0.2 - p.y, 0.0), 1.6);
  let roof = edge(p.z + 0.9) * edge(p.y - 0.16 + 0.22 * (p.z + 0.85));
  let door = line(p.z + 0.68 - 0.12 * p.y, 0.028) * step(-1.0, p.z);
  let frame = max(max(edge(sill + 0.03 - p.y), line(front, 0.04)), max(roof, door));
  let flank = roof * edge(s - 0.3 - 0.12 * (p.z + 0.85));

  var skin = Livery(vec3f(0.0), frame, 0.0, 0.0, vec2f(0.0), 0.0);
  let canopy = p.y > sill + 0.001 && p.z < -0.281 && p.z > -2.45;
  skin.color = select(select(select(body, mix(SMOKED, WHITE, flank), canopy), fins, fin), wings, wing);
  skin.matt = select(walk, 0.0, wing || fin);
  // Doors of the cabin and of the wheels, the joint where the wings fold, and the flaps.
  let entry = abs(pane(vec2f(p.z + 1.14, p.y + 0.1), vec2f(0.5, 0.34), 0.12));
  let wheel = abs(pane(vec2f(s - 0.84, p.z - 0.25), vec2f(0.17, 0.36), 0.16));
  let leg = abs(pane(vec2f(s, p.z + 2.0), vec2f(0.1, 0.42), 0.05));
  let seams = max(line(entry, 0.003) * step(-0.45, p.y), max(line(wheel, 0.004), line(leg, 0.004)) * f32(!top));
  let cowl = max(line(p.y - 0.4, 0.0025) * step(0.0, p.z), line(p.z - 0.02, 0.0025)) * step(0.3, p.y);
  let foil = max(line(uv.y - 0.62, 0.004), max(line(uv.x - 0.76, 0.003) * step(uv.y, 2.75), line(uv.y - 2.75, 0.003) * step(0.76, uv.x)) * step(0.62, uv.y));
  skin.seams = select(max(seams, cowl), foil, wing) * f32(!fin && !(wing && tail));
  return skin;
}

/// What differs from the materials that all aircraft share.
fn seaplaneFinish(finish: Finish, material: u32, p: vec3f, n: vec3f) -> Finish {
  if (material == METAL) { return Finish(APRICOT, 0.35, 0.0, 1.0); }
  if (material == INTERIOR && p.y > 0.3) { return Finish(vec3f(0.008), 0.9, 0.0, 0.0); }
  // A satin coat, as a mirror of sky and sea would drown the colours.
  if (material != PILOT) { return Finish(finish.albedo, 0.65, finish.metal, 0.4 * finish.coat); }
  // The pilot in the left seat wears a cap, the passenger dark hair.
  let left = p.x < 0.0;
  return crewFinish(p - vec3f(select(0.27, -0.27, left), 0.06, -0.95), select(APRICOT, TEAL * 1.5, left),
    select(vec3f(0.035, 0.016, 0.008), WHITE, left), SMOKED, 0.0);
}
