"""Takes meshes to Blender: bakes light on them with Cycles, renders previews."""

import math
import os
import sys
import time
from dataclasses import dataclass, field

import bpy
import export
import kit
import numpy as np
from mathutils import Matrix, Vector

LOOKS = {  # Linear colour, roughness, metal; for the light that bounces, and for previews.
    "ceramic": ((0.72, 0.70, 0.66), 0.4, 0),
    "dark": ((0.05, 0.05, 0.055), 0.5, 0),
    "brass": ((0.80, 0.56, 0.28), 0.3, 1),
    "timber": ((0.42, 0.25, 0.125), 0.45, 0),
    "smoked": ((0.10, 0.055, 0.032), 0.5, 0),
    "indigo": ((0.04, 0.06, 0.12), 0.9, 0),
    "oat": ((0.45, 0.39, 0.30), 0.9, 0),
    "foil": ((0.85, 0.65, 0.35), 0.25, 1),
    "metal": ((0.55, 0.55, 0.56), 0.35, 1),
    "tread": ((0.03, 0.03, 0.03), 0.7, 0),
    "radiator": ((0.82, 0.82, 0.80), 0.35, 0),
    "lamp": ((1, 1, 1), 0.5, 0),
    "gasket": ((0.015, 0.015, 0.015), 0.6, 0),
    "paper": ((0.8, 0.75, 0.65), 0.8, 0),
    "leaf": ((0.05, 0.09, 0.03), 0.6, 0),
    "berth": ((0.1, 0.08, 0.06), 0.5, 0),
    "white": ((0.75, 0.72, 0.67), 0.6, 0),
    "beacon": ((0.3, 0.3, 0.3), 0.3, 0),
    "porcelain": ((0.75, 0.76, 0.74), 0.15, 0),
    "lens": ((0.2, 0.2, 0.2), 0.1, 0),
    "water": ((0.02, 0.04, 0.04), 0.05, 0),
    "soil": ((0.05, 0.035, 0.025), 0.9, 0),
    "deck": ((0.36, 0.27, 0.19), 0.7, 0),
    "veil": ((0.7, 0.66, 0.58), 0.8, 0),
    "panel": ((0.70, 0.68, 0.64), 0.4, 0),
    "paving": ((0.45, 0.43, 0.39), 0.8, 0),
    "bark": ((0.22, 0.18, 0.13), 0.9, 0),
    "hall": ((0.4, 0.3, 0.2), 0.6, 0),
    "spot": ((1, 1, 1), 0.5, 0),
    "skin": ((0.36, 0.22, 0.15), 0.6, 0),
    "drawing": ((0.75, 0.72, 0.66), 0.8, 0),
    "crayon": ((0.4, 0.2, 0.1), 0.5, 0),
    "folded": ((0.6, 0.45, 0.35), 0.8, 0),
    "battens": ((0.36, 0.21, 0.105), 0.5, 0),
    "wire": ((0.5, 0.5, 0.5), 0.4, 1),
    "filament": ((1, 1, 1), 0.5, 0),
    "night": ((0.1, 0.09, 0.08), 0.8, 0),
    "cells": ((0.02, 0.025, 0.06), 0.25, 0),
}
GLOW = {"filament": 14.0, "spot": 260.0, "veil": 0.35, "hall": 0.5, "lamp": 14.0, "paper": 2.2, "berth": 1.2, "lens": 0.0, "beacon": 0.0}
WARM = (1.0, 0.62, 0.30)
CLEAR = ("glass", "floorglass")


@dataclass
class Part:
    name: str
    mesh: kit.Mesh
    instances: list = field(default_factory=lambda: [np.eye(4)])
    longest: object = 0.5
    baked: bool = True
    motion: str = ""  # What moves it at run time, see src/things/scenery.ts.
    layer: str = "solid"
    sample: int = 0  # Which instance the light is baked for.
    distant: bool = False  # Whether it is never seen from near, so that the twin is all it needs.
    baked_at: np.ndarray | None = None  # Where it stands meanwhile, if it moves about later.
    scene: bool = True  # Whether it stands in the light of others.
    data: dict = field(default_factory=dict)

    @property
    def places(self):
        return self.instances if self.baked_at is None else [self.baked_at]

    def build(self):
        v, uv, t, mat, tone = self.mesh.arrays(self.longest)
        self.data = weld(v, uv, t, mat, tone, kit.corner_normals(v, t, mat))
        return self


def with_twins(build):
    """Parts, each followed by its simpler twin, which light reaches as if it stood in place of the first."""
    parts = build()
    kit.Detail.fine = False
    twins = {p.name: p for p in build()}
    kit.Detail.fine = True
    out = []
    for part in parts:
        out.append(part.build())
        twin = twins[part.name]
        near = twin.longest
        twin.longest = (lambda p, f=near: f(p) * 1.8) if callable(near) else near * 1.8
        twin.build()
        # Not worth it for what is simple anyway.
        if len(twin.data["t"]) < 0.8 * len(part.data["t"]) and len(part.data["t"]) * len(part.instances) > 3000:
            twin.scene = False
            if part.distant:
                out[-1] = twin
            else:
                twin.name += "~"
                out.append(twin)
    return out


def weld(v, uv, t, mat, tone, normals):
    """One vertex for each combination of position, normal, material and texture coordinate."""
    k = t.ravel()
    key = np.concatenate(
        [
            np.round(v[k] * 2e4),
            np.round(normals.reshape(-1, 3) * 500),
            np.round(uv[k] * 1000),
            np.repeat(mat, 3)[:, None],
            np.round(np.repeat(tone, 3) * 255)[:, None],
        ],
        1,
    ).astype(np.int64)
    _, first, index = np.unique(key, axis=0, return_index=True, return_inverse=True)
    index = index.reshape(-1, 3)
    # Triangles so small that their corners became one would crash Blender.
    whole = (index[:, 0] != index[:, 1]) & (index[:, 1] != index[:, 2]) & (index[:, 2] != index[:, 0])
    index, faces = index[whole], v[t].mean(1)[whole]
    centre = np.zeros((len(first), 3))
    np.add.at(centre, index.ravel(), np.repeat(faces, 3, 0))
    centre /= np.maximum(np.bincount(index.ravel(), minlength=len(first)), 1)[:, None]
    return dict(
        p=v[k][first],
        n=normals.reshape(-1, 3)[first],
        uv=uv[k][first],
        t=index,
        centre=centre,
        mat=np.repeat(mat, 3)[first],
        tone=np.repeat(tone, 3)[first],
        light=np.ones((len(first), 4)) * [0, 0.5, 0.5, 1],
    )


TO_BLENDER = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])


def blender_matrix(m):
    return Matrix((TO_BLENDER @ m @ TO_BLENDER.T).tolist())


def material(name):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    if name in CLEAR:
        b.inputs["Base Color"].default_value = (1, 1, 1, 1)
        b.inputs["Roughness"].default_value = 0.0
        b.inputs["Alpha"].default_value = 0.12
        b.inputs["Metallic"].default_value = 0.0
        return m
    colour, rough, metal = LOOKS[name]
    b.inputs["Base Color"].default_value = (*colour, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if name in GLOW:
        b.inputs["Emission Color"].default_value = (*WARM, 1)
        b.inputs["Emission Strength"].default_value = GLOW[name]
    return m


def lamps(on):
    for name in GLOW:
        if name in bpy.data.materials:
            m = bpy.data.materials[name]
            b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            b.inputs["Emission Strength"].default_value = GLOW[name] * on


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "METAL"
    s.cycles.device = "GPU"
    s.view_settings.view_transform = "AgX"
    w = bpy.data.worlds.new("world")
    s.world = w
    w.use_nodes = True


def world(below, above, sun=0.0, direction=(1, 0.5, 0.3)):
    """Uniform light from the lower and the upper half, and a sun."""
    s = bpy.context.scene
    tree = s.world.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputWorld")
    back = tree.nodes.new("ShaderNodeBackground")
    geometry = tree.nodes.new("ShaderNodeTexCoord")
    split = tree.nodes.new("ShaderNodeSeparateXYZ")
    step = tree.nodes.new("ShaderNodeMapRange")
    step.inputs["From Min"].default_value, step.inputs["From Max"].default_value = -0.01, 0.01
    mix = tree.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    colours = [i for i in mix.inputs if i.type == "RGBA"]
    grey = lambda c: (*((c,) * 3 if np.isscalar(c) else c), 1)
    colours[0].default_value, colours[1].default_value = grey(below), grey(above)
    tree.links.new(geometry.outputs["Generated"], split.inputs[0])
    tree.links.new(split.outputs["Z"], step.inputs["Value"])
    tree.links.new(step.outputs[0], mix.inputs[0])
    tree.links.new(next(o for o in mix.outputs if o.type == "RGBA"), back.inputs[0])
    tree.links.new(back.outputs[0], out.inputs[0])
    if "sun" in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects["sun"])
    if sun:
        light = bpy.data.lights.new("sun", "SUN")
        light.energy, light.angle = sun, math.radians(0.53)
        o = bpy.data.objects.new("sun", light)
        d = np.array([direction[0], -direction[2], direction[1]])
        o.rotation_euler = Vector(d).to_track_quat("Z", "Y").to_euler()
        s.collection.objects.link(o)


def populate(parts):
    for part in parts:
        if not part.data:
            part.build()
        d = part.data
        me = bpy.data.meshes.new(part.name)
        p = d["p"] @ TO_BLENDER[:3, :3].T
        me.from_pydata(p.tolist(), [], d["t"].tolist())
        used = np.unique(d["mat"])
        for i in used:
            me.materials.append(material(kit.MATERIALS[i]))
        me.polygons.foreach_set("material_index", np.searchsorted(used, d["mat"][d["t"][:, 0]]).astype(np.int32))
        me.polygons.foreach_set("use_smooth", np.ones(len(d["t"]), bool))
        me.normals_split_custom_set((d["n"] @ TO_BLENDER[:3, :3].T)[d["t"].ravel()].tolist())
        me.update()
        for i, m in enumerate(part.places):
            o = bpy.data.objects.new(f"{part.name}.{i}", me)
            o.matrix_world = blender_matrix(m)
            o.hide_render = not part.scene
            bpy.context.scene.collection.objects.link(o)


def bake(parts, samples=1024, rounds=2):
    """Fills the light of all vertices: own lamps, from below, from above, occlusion."""
    parts = [p for p in parts if p.baked]
    s = bpy.context.scene
    pos, nor, offsets = [], [], [0]
    for part in parts:
        d, m = part.data, part.places[part.sample]
        # Light is looked for a little away from edges, where a wall may stand, along the surface and just above it.
        inward = d["centre"] - d["p"]
        inward -= d["n"] * np.sum(inward * d["n"], 1, keepdims=True)
        far = np.linalg.norm(inward, axis=1, keepdims=True)
        # Wires have no corners but at their ends, which are within what they are fixed to.
        most = np.where(np.isin(d["mat"], [kit.ID["wire"], kit.ID["filament"]]), 0.6, 0.015)[:, None]
        p = d["p"] + inward / np.maximum(far, 1e-9) * np.minimum(most, far * 0.25) + d["n"] * 0.004
        pos.append(p @ m[:3, :3].T + m[:3, 3])
        nor.append(kit.unit(d["n"] @ m[:3, :3].T))
        offsets.append(offsets[-1] + len(p))
    p, n = np.concatenate(pos) @ TO_BLENDER[:3, :3].T, np.concatenate(nor) @ TO_BLENDER[:3, :3].T
    count = len(p)
    width = 1024
    height = math.ceil(count / width)
    a = kit.unit(np.cross(n, np.where(np.abs(n[:, 2:]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])))
    b = np.cross(n, a)
    e = 0.0015
    corners = np.stack([p - e * a - e * b, p + 2 * e * a - e * b, p - e * a + 2 * e * b], 1).reshape(-1, 3)
    me = bpy.data.meshes.new("probes")
    me.from_pydata(corners.tolist(), [], np.arange(count * 3).reshape(-1, 3).tolist())
    texel = np.stack([np.arange(count) % width, np.arange(count) // width], 1)
    uv = np.stack([texel, texel + [1.3, 0], texel + [0, 1.3]], 1) / [width, height]
    me.uv_layers.new(name="uv").data.foreach_set("uv", uv.astype(np.float32).ravel())
    m = bpy.data.materials.new("probe")
    m.use_nodes = True
    shader = next(x for x in m.node_tree.nodes if x.type == "BSDF_PRINCIPLED")
    diffuse = m.node_tree.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs[0].default_value = (1, 1, 1, 1)
    out = next(x for x in m.node_tree.nodes if x.type == "OUTPUT_MATERIAL")
    m.node_tree.links.new(diffuse.outputs[0], out.inputs[0])
    m.node_tree.nodes.remove(shader)
    image = bpy.data.images.new("light", width, height, float_buffer=True)
    node = m.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    m.node_tree.nodes.active = node
    me.materials.append(m)
    o = bpy.data.objects.new("probes", me)
    s.collection.objects.link(o)
    for kind in ("camera", "diffuse", "glossy", "transmission", "volume_scatter", "shadow"):
        setattr(o, f"visible_{kind}", False)
    hidden = [x for x in s.objects if x.hide_render]
    clear = [x for x in s.objects if x.type == "MESH" and any(q and q.name in CLEAR for q in x.data.materials)]
    for x in clear:
        x.hide_render = True
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    s.cycles.samples = samples
    s.cycles.use_denoising = False
    s.cycles.max_bounces = s.cycles.diffuse_bounces = 5
    s.cycles.sample_clamp_indirect = 4.0
    s.render.bake.margin = 0
    result = []
    for name, below, above, own in (("own", 0, 0, 1), ("below", 1, 0, 0), ("above", 0, 1, 0), ("occlusion", 0, 0, 0)):
        begun = time.time()
        world(below, above)
        lamps(own)
        if name == "occlusion":
            s.world.light_settings.distance = 1.5
            bpy.ops.object.bake(type="AO", margin=0)
        else:
            bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"}, margin=0)
        px = np.empty(width * height * 4, np.float32)
        image.pixels.foreach_get(px)
        value = px.reshape(-1, 4)[:count, :3]
        result.append(value[:, 0] if own else value.mean(1))
        print(f"baked {name}: {count} points in {time.time() - begun:.0f} s, mean {result[-1].mean():.3f}", flush=True)
    light = np.stack(result, 1)
    for part, i, j in zip(parts, offsets, offsets[1:]):
        part.data["light"] = smooth(part.data, light[i:j], rounds)
    bpy.data.objects.remove(o)
    lamps(1)
    for x in clear:
        x.hide_render = x in hidden


def smooth(d, light, rounds):
    """Takes noise off by averaging with neighbours of the same normal."""
    e = np.concatenate([d["t"][:, [0, 1]], d["t"][:, [1, 2]], d["t"][:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    w = np.maximum(np.sum(d["n"][e[:, 0]] * d["n"][e[:, 1]], 1), 0) ** 8 * 0.12
    for _ in range(rounds):
        total, weight = light.copy(), np.ones(len(light))
        np.add.at(total, e[:, 0], light[e[:, 1]] * w[:, None])
        np.add.at(weight, e[:, 0], w)
        light = total / weight[:, None]
    return light


def camera(eye, to, fov=50.0, roll=0.0):
    s = bpy.context.scene
    cam = bpy.data.objects.get("camera") or bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    if cam.name not in s.collection.objects:
        s.collection.objects.link(cam)
    f = lambda p: Vector((p[0], -p[2], p[1]))
    cam.location = f(eye)
    cam.rotation_euler = (f(to) - f(eye)).to_track_quat("-Z", "Y").to_euler()
    cam.data.sensor_fit = "VERTICAL"
    cam.data.angle = math.radians(fov)
    cam.data.clip_start, cam.data.clip_end = 0.02, 1e5
    s.camera = cam


def render(path, eye, to, fov=50.0, size=(1100, 700), samples=48, exposure=0.0):
    s = bpy.context.scene
    camera(eye, to, fov)
    s.render.resolution_x, s.render.resolution_y = size
    s.render.resolution_percentage = 100
    s.cycles.samples = samples
    s.cycles.use_denoising = True
    s.view_settings.exposure = exposure
    s.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("rendered", path, flush=True)


def main(name, build, views, sea=False):
    """Without arguments, models the thing, bakes its light and writes its file. After `--`, `view=a,b` renders some of
    `views` instead, `to=folder` says where, and `ev=1` how many stops brighter."""
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    options = dict(a.split("=", 1) for a in args)
    reset()
    parts = with_twins(build)
    populate(parts)
    if "view" not in options:
        bake(parts)
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../assets/things")
        os.makedirs(folder, exist_ok=True)
        export.write(os.path.join(folder, f"{name}.bin"), parts)
        return
    if sea:
        bpy.ops.mesh.primitive_plane_add(size=20000)
        bpy.context.object.data.materials.append(material("water"))
    world((0.2, 0.33, 0.5), (0.1, 0.18, 0.4), 5.0, (0.7, 0.45, 0.45))
    for view in options["view"].split(","):
        path = os.path.join(options.get("to", "."), f"{name}_{view}.png")
        render(path, **views[view], exposure=float(options.get("ev", 0)))
