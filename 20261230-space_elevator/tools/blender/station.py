"""The station at geostationary height. The origin is the floor of a climber that has arrived.

From below: a cage of 16 ribs shaped like a bud, open towards the Earth, with a glazed gallery around its belly; the
berth; a ring for living that turns; a trunk with modules and, north and south, radiators that the sun sees edge-on.
The flower on top is drawn by petals.wgsl.

blender --background --factory-startup --python tools/blender/station.py"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio
from kit import Mesh, azimuth, move, polar, turn, unit
from shapes import along, clump, rib
from studio import Part

N = 16
S = 360 / N
CAGE, _ = along([(9.4, -88), (13.5, -82), (20.5, -68), (23.6, -52), (21.0, -35), (15.0, -20), (11.6, -8), (10.6, 6), (10.6, 30)], 48)
RING_R, RING_Y = 100.0, 22.0
RING = 64
GARDENS = [2, 3, 4, 5, 6, 34, 35, 36, 37, 38]
A = 180 / RING


def glazing(m, profile, a0, a1, bays, rows, n=3, tone=0.5):
    """A band of rooms with windows: `HALL` in surfaces.wgsl draws one for every 3.2 by 2.9 units of (u, v)."""
    p = np.asarray(profile, float)
    v = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    a = np.linspace(a0, a1, n + 1)
    points = np.array([[polar(r, t, y) for t in a] for r, y in p])
    uv = np.array([[(3.2 * bays * j / n, 2.9 * rows * h / v[-1]) for j in range(n + 1)] for h in v])
    m.grid(points, "hall", uv, tone)


def cage_sector():
    """Ribs, hoops and the gallery, from azimuth 0 to one step on."""
    m = Mesh(41)
    s = np.linspace(0, 1, len(CAGE))
    deep = 0.55 + 0.55 * np.sin(np.pi * np.clip(s * 1.25, 0, 1)) ** 0.8
    out = rib(m, CAGE, deep, 0.34)
    inner = np.array([(p[0] - o[0] * (d * 0.5 + 0.03), p[1] - o[1] * (d * 0.5 + 0.03), 0) for p, o, d in zip(CAGE, out, deep)])
    m.sweep(inner, [(-0.13, -0.03), (0.13, -0.03), (0.13, 0.03), (-0.13, 0.03), (-0.13, -0.03)], "timber", None, tone=0.5)
    # One fine line of light in the middle of each.
    m.wire(inner[2:] + [-0.031, 0, 0], 0.007, 5, "filament")
    radius = lambda y: np.interp(y, CAGE[:, 1], CAGE[:, 0])
    # The lower ring frames the Earth.
    q = np.radians(np.linspace(0, 360, 15))
    m.lathe(np.stack([9.42 + 0.34 * np.cos(q), -88.46 + 0.34 * np.sin(q)], 1), "panel", 0, S, 8, 0.4)
    m.ring(8.94, 9.02, -88.66, -88.30, "brass", 0, S, 8, 0.01, 0.4)
    m.ring(9.02, 9.30, -88.44, -88.36, "timber", 0, S, 8, 0.01, 0.5)
    m.ring(9.72, 9.74, -88.51, -88.49, "lamp", 0, S, 4, 0.004, 0.4)
    for y in (-80, -71, -61, -33, -23, -14, -5):
        r = radius(y)
        m.wire([polar(r, a, y) for a in np.linspace(0, S, 7)], 0.10, 8)
    for y0, y1 in ((-80, -71), (-71, -61), (-33, -23), (-23, -14)):
        for a, b in ((0, S), (S, 0)):
            m.wire([polar(radius(y0), a, y0), polar(radius(y1), b, y1)], 0.022)
    # Gallery: a tube of glass and timber around the belly.
    c, k = (25.6, -48.5), 2.9
    t = np.radians(np.arange(0, 361, 20))
    tube = np.stack([c[0] + k * np.cos(t), c[1] + 1.08 * k * np.sin(t)], 1)
    m.lathe(tube[0:6], "panel", 0, S, 5, 0.5)
    m.lathe(tube[5:9], "panel", 0, S, 5, 0.6)
    glazing(m, tube[8:13], 0, S, 3, 1, 5)
    glazing(m, tube[13:18], 0, S, 3, 1, 5)
    m.lathe(tube[12:14], "panel", 0, S, 5, 0.5)
    m.lathe(tube[17:19], "panel", 0, S, 5, 0.5)
    for a in np.arange(0, S, S / 4):
        with m.at(azimuth(a)):
            p = np.stack([c[0] + (k + 0.05) * np.cos(t), c[1] + 1.08 * (k + 0.05) * np.sin(t), 0 * t], 1)
            m.tube(p[7:19], 0.055, "brass", 6, tone=0.5)
    for a, b in ((c[0], c[1] + 1.08 * k), (c[0] + k, c[1])):
        m.ring(a - 0.12, a + 0.12, b - 0.05, b + 0.12, "brass", 0, S, 5, 0.02, 0.5)
    with m.at(azimuth(S / 2)):
        m.cylinder((22.9, -48.5, 0), (23.4, -48.5, 0), 0.5, "metal", 14, bevel=0.05)
    return m


def berth_sector():
    """Where the climber is held, and the drum below the ring that turns."""
    m = Mesh(42)
    m.ring(9.7, 11.6, -1.6, -0.3, "panel", 0, S, 4, 0.12, 0.5)
    m.ring(9.55, 9.72, -1.2, -0.7, "brass", 0, S, 4, 0.03, 0.5)
    m.lathe([(9.9, -0.28), (10.0, -0.28)], "lamp", 0, S, 4, 0.4, flip=True)
    # Drums of the bearing.
    for y0, y1, mat in ((12.0, 15.8, "panel"), (28.2, 32.0, "panel")):
        m.ring(10.9, 13.2, y0, y1, mat, 0, S, 4, 0.25, 0.5)
        m.ring(13.18, 13.28, (y0 + y1) / 2 - 0.12, (y0 + y1) / 2 + 0.12, "brass", 0, S, 4, 0.02, 0.5)
        glazing(m, [(13.25, y0 + 0.55), (13.25, y0 + 1.65)], 0, S, 4, 1)
    return m


HINGE = (10.2, -0.9)


def arm():
    """One of 16 that swing in under the eave of a climber that has arrived. The origin is its hinge."""
    m = Mesh(54)
    x, y = HINGE
    m.sweep(
        [(0, 0, 0), (8.6 - x, 0.6 - y, 0), (7.5 - x, 2.95 - y, 0), (7.06 - x, 2.98 - y, 0)],
        [(-0.10, -0.14), (0.10, -0.14), (0.10, 0.14), (-0.10, 0.14), (-0.10, -0.14)],
        "metal",
        (0, 1, 0.01),
        tone=0.6,
    )
    m.box((0.12, 0.34, 0.9), "tread", (7.06 - x, 2.98 - y, 0), 0.03)
    m.cylinder((0, 0, -0.3), (0, 0, 0.3), 0.17, "brass", 14, bevel=0.03)
    return m


def strip_and_rails(m, skin, c):
    """The line of light on the inner side, which falls on spokes and hub, and rails for hands in gloves."""
    m.ring(c[0] - 6.03, c[0] - 5.92, c[1] - 0.22, c[1] + 0.22, "lamp", -A, A, 2, 0.01, 0.3)
    for y in (-0.42, 0.42):
        m.ring(c[0] - 6.16, c[0] - 5.90, c[1] + y - 0.04, c[1] + y + 0.04, "ceramic", -A, A, 2, 0.01, 0.4)
    for i in (17, 23, 29):
        p, q = skin[i], c + (skin[i] - c) * 1.055
        for a in np.linspace(-A, A, 5)[:-1]:
            m.cylinder(polar(p[0], a, p[1]), polar(q[0], a, q[1]), 0.022, "metal", 5, caps=False)
        m.tube([polar(q[0], a, q[1]) for a in np.linspace(-A, A, 4)], 0.030, "brass", 6, caps=False, tone=0.6)


def plants(m, ground, middle):
    """What grows in the garden, inwards from its ground: shrubs, broad trees, slim ones, bamboo up to the glass, vines."""
    r = m.random

    def spot(low, high):
        """A place beside the path, where up is towards the axis of the ring."""
        a, y = r.uniform(-A * 0.9, A * 0.9), r.choice([-1, 1]) * r.uniform(low, high)
        return azimuth(a), move(ground, middle + y, 0), turn("z", 90), turn("y", r.uniform(0, 360))

    def leaves(places, size, tones):
        for p in places:
            u, w = unit(r.normal(size=3)) * size, unit(r.normal(size=3)) * size * 0.7
            m.grid([[p - u - w, p + u - w], [p - u + w, p + u + w]], "leaf", None, r.uniform(*tones))

    for _ in range(34):
        with m.at(*spot(1.3, 5.3)):
            clump(m, (0, 0, 0), r.uniform(0.7, 2.4), 9)
    # Bushes close the ground between them.
    for _ in range(22):
        high, dark = r.uniform(0.5, 1.5), r.uniform(0, 0.55)
        with m.at(*spot(1.5, 5.4)):
            d = np.array([unit(q) * r.uniform(0.5, 1.0) for q in r.normal(size=(34, 3))])
            leaves(np.abs(d) * [0, high, 0] + d * [1.0, 0, 1.0], 0.27, (dark, dark + 0.4))
    for low, high, tones in ((4.0, 5.2, (0.0, 0.5)), (5.0, 6.6, (0.3, 0.9)), (6.0, 7.6, (0.1, 0.6))):
        tall = r.uniform(low, high)
        with m.at(*spot(2.0, 4.0)):
            m.tube([(0, 0, 0), (0.18, tall * 0.4, 0.1), (0.05, tall * 0.85, -0.1)], 0.10, "bark", 6)
            for k in range(3):
                b = np.array([np.cos(k * 2.1), 0.7, np.sin(k * 2.1)]) * tall * 0.17
                m.tube([(0.12, tall * 0.55, 0), b * 0.6 + [0.1, tall * 0.6, 0], b + [0.05, tall * 0.65, 0]], 0.04, "bark", 5)
            d = np.array([unit(q) * r.uniform(0.3, 1.0) ** 0.5 for q in r.normal(size=(170, 3))])
            leaves(d * [2.0, tall * 0.25, 2.0] + [0, tall * 0.80, 0], 0.36, tones)
    # Slim as a cypress.
    for _ in range(2):
        tall = r.uniform(4.5, 7.0)
        with m.at(*spot(2.4, 4.6)):
            h, a = r.uniform(0.05, 1, 120) ** 0.8, r.uniform(0, 6.28, 120)
            wide = 0.55 * np.sin(np.pi * np.clip(h, 0, 0.98)) ** 0.6
            leaves(np.stack([wide * np.cos(a), h * tall, wide * np.sin(a)], 1), 0.22, (0.0, 0.25))
    # Bamboo leans over where it meets the glass.
    with m.at(*spot(2.6, 3.6)):
        for _ in range(9):
            x, z, h, lean = r.uniform(-0.6, 0.6), r.uniform(-0.6, 0.6), r.uniform(6.5, 9.2), r.normal(size=2) * 0.7
            line = np.array([(x + lean[0] * f**3, h * f, z + lean[1] * f**3) for f in np.linspace(0, 1, 6)])
            m.tube(line, 0.035, "leaf", 5, tone=0.95, caps=False)
            f = r.uniform(0.45, 1.0, 14)
            leaves(np.stack([np.interp(f, np.linspace(0, 1, 6), line[:, k]) for k in range(3)], 1) + r.normal(size=(14, 3)) * 0.18, 0.20, (0.6, 1.0))
    # Vines hang from the purlins.
    for _ in range(5):
        a, y, long = r.uniform(-A, A), r.uniform(-3.2, 3.2), r.uniform(1.5, 4.0)
        with m.at(azimuth(a), move(ground - 9.6, middle + y, 0)):
            f = np.linspace(0, 1, int(long * 9))
            leaves(np.stack([f * long, 0.12 * np.sin(9 * f + a), 0.12 * np.cos(7 * f)], 1) + r.normal(size=(len(f), 3)) * 0.05, 0.12, (0.2, 0.7))


def garden_sector():
    """Part of the ring is a garden under glass. Its ground is on the outer side."""
    m = Mesh(51)
    c = np.array([RING_R, RING_Y])
    skin, _ = section(c)
    m.lathe(skin[12:28], "panel", -A, A, 3, 0.5)
    strip_and_rails(m, skin, c)
    m.lathe(c + (skin[12:28] - c)[::-1] * 0.965, "white", -A, A, 3, 0.5)
    # Ground, a path of timber, and what grows there.
    ground = c[0] + 4.4
    m.lathe([(ground, c[1] - 5.6), (ground + 0.05, c[1] - 1.0), (ground + 0.05, c[1] + 1.0), (ground, c[1] + 5.6)][::-1], "soil", -A, A, 3, 0.5)
    m.lathe([(ground - 0.12, c[1] + 0.8), (ground - 0.12, c[1] - 0.8)], "deck", -A, A, 3, 0.6)
    for y in (-0.92, 0.92):
        m.ring(ground - 0.16, ground - 0.08, c[1] + y - 0.05, c[1] + y + 0.05, "lamp", -A, A, 3, 0.01, 0.3)
    plants(m, ground, c[1])
    for a in (-A / 2, A / 2):
        with m.at(azimuth(a)):
            m.box((0.05, 0.05, 0.05), "metal", (ground - 1.0, c[1] + 0.95, 0), 0.01)
            m.cylinder((ground, c[1] + 0.95, 0), (ground - 1.0, c[1] + 0.95, 0), 0.025, "brass", 6)
            m.ball((ground - 1.1, c[1] + 0.95, 0), 0.16, "lamp", 10)
    # Ribs and purlins of the glass.
    arc = np.concatenate([skin[27:-1], skin[0:13]])
    for a, w in ((-A, 0.20), (-A / 3, 0.07), (A / 3, 0.07)):
        with m.at(azimuth(a)):
            m.tube(np.stack([arc[:, 0], arc[:, 1], 0 * arc[:, 0]], 1), w, "ceramic", 6, tone=0.6)
    for q in arc[::4]:
        m.tube([polar(q[0], a, q[1]) for a in np.linspace(-A, A, 4)], 0.05, "brass", 6, caps=False, tone=0.5)
    return m


def bulkhead():
    """The wall between the garden and the rest of the ring, at azimuth 0 with the garden towards +z."""
    m = Mesh(53)
    c = np.array([RING_R, RING_Y])
    skin, _ = section(c)
    for z, flip in ((-0.12, True), (0.12, False)):
        rows = [[(q[0], q[1], z) for q in c + (skin - c) * f] for f in (1.012, 0.62, 0.30, 0.001)]
        m.grid(rows, "panel", [[(q[0], q[1]) for q in c + (skin - c) * f] for f in (1.012, 0.62, 0.30, 0.001)], 0.5, flip=flip)
    rim = c + (skin[:-1] - c) * 1.012
    m.tube(np.stack([rim[:, 0], rim[:, 1], 0 * rim[:, 0]], 1), 0.24, "ceramic", 8, closed=True, tone=0.5)
    m.box((2.3, 1.5, 0.1), "timber", (c[0] + 3.2, c[1], 0.14), 0.03, 0)
    m.box((2.5, 1.7, 0.08), "brass", (c[0] + 3.2, c[1], 0.12), 0.03, 0)
    m.box((0.06, 1.2, 0.06), "lamp", (c[0] + 1.7, c[1], 0.2), 0.01, 1)
    return m


def garden_glass():
    m = Mesh(52)
    skin, _ = section(np.array([RING_R, RING_Y]))
    m.lathe(np.concatenate([skin[27:-1], skin[0:13]])[::2], "glass", -A, A, 3, 0.5)
    return m


def section(c):
    """Outline of the ring from the middle of its inner side, by way of the side that faces the Earth."""
    p = [(-5.9, 0), (-5.4, -4.2), (-3.2, -6.7), (0.2, -7.7), (3.6, -7.0), (5.8, -4.6), (6.6, 0), (5.8, 4.6), (3.4, 7.0), (0, 7.7), (-3.4, 6.7), (-5.4, 4.2), (-5.9, 0)]
    return along(c + np.array(p), 40)


def ring_sector():
    """The ring for living: the floor is on its outer side."""
    m = Mesh(43)
    c = np.array([RING_R, RING_Y])
    skin, _ = section(c)
    # Windows look at the Earth below; the garden has its glass on the inner side.
    for i, j in ((0, 7), (13, 27), (27, 30), (36, 40)):
        m.lathe(skin[i : j + 1], "panel", -A, A, 3, 0.5)
    glazing(m, skin[7:11], -A, A, 3, 1)
    glazing(m, skin[10:14], -A, A, 3, 1)
    glazing(m, skin[30:33], -A, A, 3, 1)
    glazing(m, skin[33:37], -A, A, 3, 1)
    strip_and_rails(m, skin, c)
    # Frames outside, a deeper one at the joint of each sector.
    big = c + (skin[:-1:2] - c) * 1.012
    for a, w in ((-A, 0.34), (0, 0.10)):
        with m.at(azimuth(a)):
            path = np.stack([big[:, 0], big[:, 1], 0 * big[:, 0]], 1)
            m.tube(path, w / 2, "ceramic" if w > 0.2 else "brass", 6, closed=True, tone=0.5)
    # A round hatch on top and one below, each with a rail of its own.
    for i, a in ((28, -A * 0.5), (18, A * 0.5)):
        q, out = c + (skin[i] - c) * 1.004, unit(skin[i] - c)
        with m.at(azimuth(a), move(q[0], q[1], 0), turn("z", np.degrees(np.arctan2(out[1], out[0])))):
            m.cylinder((-0.05, 0, 0), (0.10, 0, 0), 0.72, "ceramic", 22, bevel=0.03, tone=0.2)
            m.cylinder((0.08, 0, 0), (0.15, 0, 0), 0.52, "metal", 22, bevel=0.03, tone=0.6)
            m.tube([(0.15, -0.25, 0), (0.24, -0.2, 0), (0.24, 0.2, 0), (0.15, 0.25, 0)], 0.028, "brass", 6)
            for s in (-1, 1):
                m.tube([(0.0, -0.8, s * 0.95), (0.18, -0.7, s * 0.95), (0.18, 0.7, s * 0.95), (0.0, 0.8, s * 0.95)], 0.03, "brass", 6)
    # Radiating fins and a rail on the rim, small boxes that something is in.
    m.ring(c[0] + 6.62, c[0] + 7.2, c[1] - 0.07, c[1] + 0.07, "metal", -A, A, 2, 0.02, 0.5)
    r = m.random
    for _ in range(3):
        a, y = r.uniform(-A * 0.7, A * 0.7), r.choice([-1, 1]) * r.uniform(1.2, 2.7)
        with m.at(azimuth(a)):
            m.box((0.35, r.uniform(0.5, 1.4), r.uniform(0.6, 1.8)), r.choice(["metal", "white", "foil"]), (c[0] + 6.55, c[1] + y, 0), 0.05)
    return m


def spoke():
    """One of 8, along x, with its cables."""
    m = Mesh(44)
    m.cylinder((13.9, RING_Y, 0), (RING_R - 5.6, RING_Y, 0), 1.05, "panel", 18, tone=0.6)
    for x in np.arange(18, 93, 7.4):
        m.cylinder((x, RING_Y, 0), (x + 0.22, RING_Y, 0), 1.16, "brass", 18, tone=0.5)
    for y in (-1, 1):
        for z in (-9, 9):
            p0 = np.array([14.2, RING_Y + y * 7.0, z * 0.12])
            p1 = np.array([RING_R - 5.0, RING_Y + y * 4.4, z])
            m.wire([p0, p1], 0.05)
    m.cylinder((RING_R - 9.5, RING_Y, 0), (RING_R - 5.4, RING_Y, 0), 1.05, "panel", 18, r1=2.4, tone=0.5)
    m.lathe([(14.6, RING_Y - 7.6), (15.0, RING_Y - 5.2), (15.0, RING_Y + 5.2), (14.6, RING_Y + 7.6)], "panel", -22.5, 22.5, 6, 0.5)
    for y in (-5.0, 5.0):
        m.ring(14.95, 15.10, RING_Y + y - 0.2, RING_Y + y + 0.2, "brass", -22.5, 22.5, 6, 0.03, 0.5)
    for a in (-15, 0, 15):
        for y in (-3.2, 3.2):
            with m.at(azimuth(a)):
                m.box((0.12, 1.1, 1.9), "ceramic", (15.02, RING_Y + y, 0), 0.05)
                m.grid([[(15.09, RING_Y + y + q, z) for z in (-0.75, 0.75)] for q in (-0.35, 0.35)], "berth", [[(5 + z, 5 + q * 0.5) for z in (-0.75, 0.75)] for q in (-0.35, 0.35)], 0.5)
    return m


HOOP_R = 66.0
TOP = 112.0


def hoop_eighth():
    """A narrow hoop that turns the other way, so that the ring does not resist being turned once a day with the Earth."""
    m = Mesh(48)
    y = RING_Y + 11.5
    t = np.linspace(0, 45, 13)
    m.lathe([(HOOP_R + a, y + b) for a, b in ((-0.45, -1.3), (0.45, -1.3), (0.60, 0), (0.45, 1.3), (-0.45, 1.3), (-0.60, 0), (-0.45, -1.3))], "panel", 0, 45, 12, 0.3)
    for b in (-1.36, 1.36):
        m.tube([polar(HOOP_R, a, y + b) for a in t], 0.10, "brass", 8, tone=0.5, caps=False)
    for a in (0, 22.5):
        with m.at(azimuth(a)):
            m.box((1.5, 3.1, 0.35), "metal", (HOOP_R, y, 0), 0.06, tone=0.4)
    # Spokes in pairs, like those of a bicycle's wheel.
    for a, s in ((0, 1), (22.5, -1)):
        m.wire([polar(15.2, a + s * 14, y + 1.6 * s), polar(HOOP_R - 0.5, a, y)], 0.05)
    m.lathe([(14.7, y - 2.2), (15.3, y - 1.9), (15.3, y + 1.9), (14.7, y + 2.2)], "metal", 0, 45, 8, 0.4)
    return m


def trunk_eighth():
    """An open mast around the space where a folded flower stands."""
    m = Mesh(45)
    a = 45
    r = 10.4
    m.cylinder(polar(r, 0, 32), polar(r * 0.82, 0, TOP), 0.20, "ceramic", 10, tone=0.5)
    y = np.linspace(32, TOP, 11)
    q = np.interp(y, [32, TOP], [r, r * 0.82])
    for i in range(11):
        m.wire([polar(q[i], 0, y[i]), polar(q[i], a, y[i])], 0.10, 8)
        if i < 10:
            j = i % 2
            m.wire([polar(q[i + j], 0, y[i + j]), polar(q[i + 1 - j], a, y[i + 1 - j])], 0.06)
    line = [polar(np.interp(h, y, q) - 0.24, 0, h) for h in (33, TOP - 1)]
    m.wire(line, 0.028, 6, "filament")
    return m


def module():
    """A pressurised drum beside the trunk, at azimuth 0."""
    m = Mesh(46)
    with m.at(move(14.9, 0, 0)):
        m.lathe([(0.01, 39.5), (1.2, 39.6), (3.0, 40.6), (3.5, 41.4), (3.5, 45)], "panel", n=36, tone=0.5)
        m.lathe([(3.5, 45), (3.62, 45.1), (3.62, 46.4), (3.5, 46.5)], "metal", n=36, tone=0.4)
        m.lathe([(3.5, 46.5), (3.5, 53)], "foil", n=36, tone=0.4)
        m.lathe([(3.5, 53), (3.62, 53.1), (3.62, 54.4), (3.5, 54.5)], "metal", n=36, tone=0.4)
        m.lathe([(3.5, 54.5), (3.5, 58.2), (3.0, 59.2), (1.2, 60.2), (0.01, 60.3)], "panel", n=36, tone=0.6)
        for k in range(6):
            with m.at(azimuth(60 * k + 30)):
                for y in (43.2, 56.4):
                    m.cylinder((3.44, y, 0), (3.60, y, 0), 0.52, "brass", 20, bevel=0.03)
                    m.grid([[(3.62, y + q, z) for z in (-0.3, 0.3)] for q in (-0.3, 0.3)], "berth", [[(5 + z, 5 + q) for z in (-0.3, 0.3)] for q in (-0.3, 0.3)], 0.5)
        m.cylinder((0, 60.2, 0), (0, 62.0, 0), 0.7, "metal", 16, bevel=0.1)
    for y in (43, 56):
        m.cylinder((9.5, y, 0), (11.6, y, 0), 0.8, "metal", 14)
    return m


BOOM_Y = 84.0


def boom():
    """Along +z: a truss with radiators, whose plane holds the sun all day."""
    m = Mesh(47)
    z0, z1, w = 9.5, 172.0, 1.7
    corners = [(-w, -w), (w, -w), (w, w), (-w, w)]
    for x, y in corners:
        m.wire([(x, BOOM_Y + y, z0), (x, BOOM_Y + y, z1)], 0.09, 8)
    z = np.arange(z0, z1 + 0.1, 5.8)
    for i, q in enumerate(z):
        for k in range(4):
            (x, y), (u, v) = corners[k], corners[(k + 1) % 4]
            m.wire([(x, BOOM_Y + y, q), (u, BOOM_Y + v, q)], 0.05)
            if i < len(z) - 1:
                f = 5.8 if (i + k) % 2 else 0
                m.wire([(x, BOOM_Y + y, q + f), (u, BOOM_Y + v, q + 5.8 - f)], 0.035)
    # Tanks and thrusters at the end.
    for k in range(4):
        t = np.radians(45 + 90 * k)
        m.ball((2.9 * np.cos(t), BOOM_Y + 2.9 * np.sin(t), 166), 1.9, "foil", 24)
    m.box((4.6, 4.6, 3.0), "metal", (0, BOOM_Y, 173.4), 0.2)
    for x in (-1.3, 1.3):
        for y in (-1.3, 1.3):
            m.cylinder((x, BOOM_Y + y, 174.9), (x, BOOM_Y + y, 176.0), 0.35, "dark", 14, r1=0.75, caps=False)
    m.ball((0, BOOM_Y + 2.6, 173.4), 0.25, "beacon", 12, tone=0.5)
    # A dish.
    with m.at(move(0, BOOM_Y - 4.5, 22), turn("x", 200)):
        t = np.linspace(0.02, 3.4, 9)
        m.lathe(np.stack([t[::-1], 0.10 * t[::-1] ** 2], 1), "white", n=40, tone=0.5)
        m.lathe(np.stack([t, 0.10 * t**2 - 0.04], 1), "white", n=40, tone=0.5)
        for k in range(3):
            m.cylinder(polar(2.6, 120 * k, 0.7), (0, 2.6, 0), 0.04, "metal", 6)
        m.cylinder((0, 2.4, 0), (0, 2.9, 0), 0.22, "metal", 12)
        m.cylinder((0, -3.0, 0), (0, 0, 0), 0.16, "metal", 10)
    return m


PANELS = np.arange(34, 160, 13.5)


def radiator():
    """One pair of leaves, to both sides of the boom at z = 0. They lie nearly edge-on to the sun, and give off heat to
    the dark. Their veins are pipes: solids.wgsl pleats the skin between them, along v."""
    m = Mesh(50)
    t = np.linspace(0, 1, 17) ** 1.15
    v = np.linspace(-1, 1, 7)
    half = 5.3 * np.maximum(np.sin(np.pi * t**0.82), 0) ** 0.72 + 0.20 * (1 - t)
    for s in (-1, 1):

        def at(i, w, lift=0.0):
            """Bends back towards its tip, and is a little hollow."""
            return (s * (2.6 + 31.5 * t[i]), BOOM_Y + w * half[i], -2.6 * t[i] ** 2 + 0.5 * w * w * half[i] / 5.3 + lift)

        rows = range(len(t))
        uv = [[(abs(w) * half[i], 2.6 + 31.5 * t[i] - 0.55 * abs(w) * half[i]) for w in v] for i in rows]
        for lift, flip in ((0.03, s < 0), (-0.03, s > 0)):
            m.grid([[at(i, w, lift) for w in v] for i in rows], "radiator", uv, 0.5, flip=flip)
        for w in (-1, 1):
            m.wire([at(i, w) for i in rows], 0.06)
        for lift in (0.10, -0.10):
            m.wire([at(i, 0, lift) for i in rows], 0.11, 6)
        m.cylinder((s * 1.6, BOOM_Y, 0), (s * 3.4, BOOM_Y, 0), 0.22, "brass", 10)
    return m


def frond():
    """Where the leaves are on both booms: like those of a fern, long in the middle and short at the end."""
    out = []
    for s in (1, -1):
        for q in PANELS:
            size = 0.42 + 0.72 * np.sin(np.pi * (0.30 + 0.62 * (q - PANELS[0]) / (PANELS[-1] - PANELS[0])))
            out.append(move(0, BOOM_Y, s * q) @ turn("x", 16) @ np.diag([size, size, s * size, 1.0]) @ move(0, -BOOM_Y, 0))
    return out


def crown():
    """The top, where the great petals are hinged and the ribbon leaves."""
    m = Mesh(48)
    m.ring(4.0, 9.0, TOP - 0.6, TOP + 0.6, "panel", n=64, bevel=0.2, tone=0.5)
    m.ring(9.0, 9.12, TOP - 0.2, TOP + 0.2, "brass", n=64, bevel=0.03)
    m.lathe([(8.8, TOP + 0.62), (8.7, TOP + 0.62)], "lamp", n=64, tone=0.5)
    m.lathe([(5.6, TOP + 0.6), (4.6, TOP + 4), (2.6, TOP + 9), (2.2, TOP + 14)], "panel", n=48, tone=0.5)
    m.ring(2.0, 2.5, TOP + 14, TOP + 14.6, "brass", n=48, bevel=0.1)
    for x in (-1, 1):
        for y in (15.6, 16.6):
            m.cylinder((x * 0.36, TOP + y, -0.7), (x * 0.36, TOP + y, 0.7), 0.35, "tread", 24, bevel=0.02)
        m.box((0.5, 2.4, 0.1), "metal", (0, TOP + 16, x * 0.8), 0.02)
    for k in range(4):
        with m.at(azimuth(45 + 90 * k)):
            m.cylinder((7.5, TOP, 0), (7.5, TOP + 12, 0), 0.05, "white", 6, r1=0.02)
            m.ball((7.5, TOP + 12, 0), 0.12, "beacon", 10, tone=0.5)
    return m


def shuttle():
    """A ship at a small port of the gallery; one leaves for Mars from further up."""
    m = Mesh(49)
    m.lathe([(0.01, -6), (0.9, -5.8), (2.0, -4.4), (2.4, -2.4), (2.4, 5), (2.1, 6.4)], "panel", n=36, tone=0.7)
    m.lathe([(2.42, -0.4), (2.45, -0.3), (2.45, 0.3), (2.42, 0.4)], "brass", n=36, tone=0.5)
    m.lathe([(2.1, 6.4), (1.9, 6.5), (1.9, 7.3), (0.8, 7.5)], "foil", n=30, tone=0.5)
    m.cylinder((0, 7.4, 0), (0, 9.2, 0), 0.5, "dark", 20, r1=1.3, caps=False)
    m.cylinder((0, -6.0, 0), (0, -6.8, 0), 0.6, "metal", 18, bevel=0.08)
    for k in range(5):
        with m.at(azimuth(26 * k - 52)):
            m.grid([[(2.43, y, z) for z in (-0.35, 0.35)] for y in (-2.0, -1.3)], "berth", [[(5 + z, 5 + q) for z in (-0.35, 0.35)] for q in (-0.17, 0.17)], 0.5)
    for s in (1, -1):
        m.box((0.08, 3.2, 9.0), "cells", (0, 3.4, s * 7.4), 0.02, 2)
        m.cylinder((0, 3.4, s * 2.3), (0, 3.4, s * 3.1), 0.12, "metal", 8)
    return m


def build():
    around = [azimuth(k * S) for k in range(N)]
    eighth = [azimuth(k * 45) for k in range(8)]
    p = polar(25.6 + 2.9 + 7.0, 33.75, -48.5)
    docked = move(*p) @ azimuth(33.75) @ turn("z", -90)
    return [
        Part("cage", cage_sector(), around, 1.6, sample=1),
        Part("berth", berth_sector(), around, 1.6, sample=1),
        Part("arms", arm(), [azimuth((k + 0.5) * S) @ move(*HINGE) for k in range(N)], 1.0, motion="arm"),
        Part("habitat", ring_sector(), [azimuth(k * 2 * A) for k in range(RING) if k not in GARDENS], 1.7, motion="spin", sample=2),
        Part("garden", garden_sector(), [azimuth(k * 2 * A) for k in GARDENS], 2.0, motion="spin", sample=1),
        Part("bulkheads", bulkhead(), [azimuth((k * 2 + e) * A) @ np.diag([1.0, 1, f, 1]) for k, e, f in ((2, -1, 1), (6, 1, -1), (34, -1, 1), (38, 1, -1))], 1.5, motion="spin"),
        Part("gardenGlass", garden_glass(), [azimuth(k * 2 * A) for k in GARDENS], 9, motion="spin", layer="glass", baked=False),
        Part("hoop", hoop_eighth(), eighth, 3.0, motion="counter"),
        Part("spokes", spoke(), eighth, 3.0, motion="spin"),
        Part("trunk", trunk_eighth(), eighth, 3.0),
        Part("modules", module(), [azimuth(k * 60 + 30) for k in range(6)], 1.2),
        Part("booms", boom(), [np.eye(4), turn("y", 180)], 3.5),
        Part("radiators", radiator(), frond(), 4.0, sample=4),
        Part("crown", crown(), longest=1.5),
        Part("shuttle", shuttle(), [docked], 1.2),
    ]


VIEWS = {
    "out": dict(eye=(280, -60, 330), to=(0, 15, 0), fov=44),
    "far": dict(eye=(-520, 140, 420), to=(0, 30, 0), fov=40),
    "down": dict(eye=(1.4, -40, 0), to=(1.41, -100, 0), fov=40),
    "belly": dict(eye=(60, -62, 40), to=(0, -40, 0), fov=50),
    "ring": dict(eye=(70, 48, 75), to=(100, 20, 0), fov=55),
}
if __name__ == "__main__":
    studio.main("station", build, VIEWS)
