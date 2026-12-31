"""The Earth Port: a ring around a lagoon, an island with the terminal, a lantern of ribs around the ribbon.

blender --background --factory-startup --python tools/blender/port.py"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import people
import quay
import studio
from kit import Mesh, azimuth, move, polar, scale, turn, unit
from quay import DECK, ISLAND, lantern
from shapes import along, clump
from studio import Part

RING = 64
A = 360 / RING / 2
BOARDING = 14.0  # Where the floor of the lounge rests.
GAP = 90  # Boats enter from the south.
RIB, _ = along([(31, 4.6), (24.5, 9.5), (17.6, 18), (12.9, 30), (10.4, 46), (9.7, 62), (10.3, 78), (12.2, 91), (14.4, 99), (18.0, 107.5)], 44)


def rib_radius(y):
    return np.interp(y, RIB[:, 1], RIB[:, 0])


def gap(a):
    return abs((a - GAP + 180) % 360 - 180) < 8


def ring_sector():
    m = Mesh(21)
    # Hull, with a line of shadow below the coping.
    m.lathe([(198.4, -2.0), (200.0, 0.2), (200.5, 1.6), (200.3, 2.62), (199.9, 2.75)], "panel", -A, A, 6, 0.4)
    m.lathe([(199.9, 2.75), (199.75, 2.77), (199.75, 2.95), (199.9, 2.97)], "gasket", -A, A, 6, 0.4)
    m.ring(197.9, 200.3, 2.97, 4.0, "paving", -A + 0.002, A - 0.002, 6, 0.04)
    # A bench of timber all the way around, with light under it.
    for i in range(4):
        m.ring(197.02 + i * 0.16, 197.17 + i * 0.16, 4.0, 4.06, "timber", -A, A, 6, 0.01)
    m.ring(197.02, 197.10, 3.92, 4.0, "smoked", -A, A, 6, 0.008, 0.4)
    m.lathe([(197.88, 3.6), (197.88, 4.0)], "white", -A, A, 6, 0.4, flip=True)
    m.lathe([(197.30, 3.90), (197.36, 3.90)], "lamp", -A, A, 6, 0.4)
    for k in range(6):
        with m.at(azimuth(-A + (k + 0.5) * 2 * A / 6)):
            m.box((0.70, 0.40, 0.08), "paving", (197.52, 3.80, 0), 0.015, 1)
    # Boards, between bands of stone.
    m.lathe([(197.9, DECK), (196.2, DECK)], "paving", -A, A, 6, 0.5)
    m.lathe([(196.2, DECK - 0.012), (182.2, DECK - 0.012)], "deck", -A, A, 9, 0.5)
    m.lathe([(182.2, DECK), (180.0, DECK), (179.96, DECK - 0.03), (179.96, DECK - 0.5)], "paving", -A, A, 6, 0.5)
    m.ring(196.18, 196.24, DECK - 0.03, DECK + 0.004, "brass", -A, A, 6, 0.002, 0.5)
    m.ring(182.16, 182.22, DECK - 0.03, DECK + 0.004, "brass", -A, A, 6, 0.002, 0.5)
    # Steps down to the water.
    for i in range(6):
        y = DECK - 0.52 * (i + 1)
        r = 180.0 - 1.05 * i
        m.lathe([(r, y), (r - 1.05, y), (r - 1.08, y - 0.03), (r - 1.08, y - 0.52)], "paving", -A, A, 6)
        if i in (0, 2):
            m.ring(r - 0.98, r - 0.20, y, y + 0.05, "timber", -A * 0.82, A * 0.82, 6, 0.01)
    m.lathe([(173.7, 0.5), (173.7, -2.5)], "panel", -A, A, 6, 0.5)
    # A lantern of paper on a post of stone and timber.
    with m.at(azimuth(0), move(181.1, DECK, 0)):
        lantern(m)
    return m


def bed_sector():
    """A bed of grasses along the promenade."""
    m = Mesh(22)
    b = A * 0.72
    r0, r1 = 187.0, 190.6
    m.ring(r0, r0 + 0.3, DECK - 0.02, DECK + 0.42, "paving", -b, b, 5, 0.03, 0.6)
    m.ring(r1 - 0.3, r1, DECK - 0.02, DECK + 0.42, "paving", -b, b, 5, 0.03, 0.6)
    for a in (-b, b):
        with m.at(azimuth(a)):
            m.box((r1 - r0, 0.44, 0.3), "paving", ((r0 + r1) / 2, DECK + 0.2, 0), 0.03, 0, 0.6)
    m.lathe([(r1 - 0.2, DECK + 0.30), (r0 + 0.2, DECK + 0.30)], "soil", -b, b, 4, 0.5)
    r = m.random
    for _ in range(46):
        a, q = r.uniform(-b * 0.93, b * 0.93), r.uniform(r0 + 0.5, r1 - 0.5)
        clump(m, polar(q, a, DECK + 0.28), r.uniform(0.5, 1.25), r.integers(9, 14))
    return m


def island_sector():
    """One of 32: deck, hall, roof."""
    a = 180 / 32
    m = Mesh(23)
    m.lathe([(62.5, -2), (64.2, 0.2), (64.9, 1.8), (64.7, 3.4), (64.3, 3.6)], "panel", -a, a, 4, 0.5)
    m.lathe([(64.3, 3.6), (64.1, 3.62), (64.1, 3.86), (64.3, 3.9)], "gasket", -a, a, 4, 0.5)
    m.lathe([(64.0, 3.70), (64.05, 3.80)], "lamp", -a, a, 4, 0.5)
    m.lathe([(64.3, 3.9), (64.6, 3.95), (64.6, 4.52), (64.52, ISLAND), (62.6, ISLAND)], "paving", -a, a, 4, 0.5)
    m.lathe([(62.6, ISLAND - 0.01), (53.5, ISLAND - 0.01)], "deck", -a, a, 6, 0.6)
    m.lathe([(53.5, ISLAND - 0.01), (39.5, ISLAND - 0.01)], "deck", -a, a, 6, 0.95)
    m.lathe([(39.5, ISLAND - 0.01), (31.5, ISLAND - 0.01)], "deck", -a, a, 6, 0.6)
    m.lathe([(31.5, ISLAND), (12.6, ISLAND), (12.5, ISLAND - 0.1), (12.5, -2)], "paving", -a, a, 4, 0.5)
    m.ring(62.55, 62.62, ISLAND - 0.03, ISLAND + 0.004, "brass", -a, a, 4, 0.002, 0.5)

    # Roof: a thin lens with timber below. It rises towards the middle.
    top, _ = along([(66.6, 10.62), (58, 11.5), (46, 12.7), (36.5, 13.5), (33.0, 13.72)], 9)
    low, _ = along([(33.0, 13.0), (40, 12.0), (52, 10.75), (66.6, 10.36)], 9)
    np.linspace(0, len(top) - 1, 5).astype(int)
    m.lathe(top, "panel", -a + 0.01, a - 0.01, 4, 0.45)
    m.lathe([(66.6, 10.36), (66.72, 10.38), (66.72, 10.58), (66.6, 10.62)], "brass", -a, a, 4, 0.5)
    m.lathe([(33.0, 13.72), (32.85, 13.68), (32.85, 13.04), (33.0, 13.0)], "brass", -a, a, 4, 0.5)
    m.lathe(low + [0, 0.16], "smoked", -a, a, 4, 0.5)
    with m.at(azimuth(a)):
        m.sweep(np.stack([top[::-1, 0], top[::-1, 1] + 0.05, 0 * top[:, 0]], 1), [(-0.03, -0.06), (0.03, -0.06), (0.03, 0.05), (-0.03, 0.05), (-0.03, -0.06)], "ceramic", (0, 1, 0), tone=0.5)
    for k in range(9):
        t = -a + (k + 0.5) * 2 * a / 9
        with m.at(azimuth(t)):
            m.sweep(np.stack([low[:, 0], low[:, 1] + 0.05, 0 * low[:, 0]], 1), [(-0.05, -0.12), (0.05, -0.12), (0.05, 0.12), (-0.05, 0.12), (-0.05, -0.12)], "timber", (0, 1, 0), tone=None)
    # Columns that taper to feet of brass, one slender pair per sector.
    for r in (37.0, 57.0):
        h = np.interp(r, low[:, 0], low[:, 1])
        m.cylinder(polar(r, 0, ISLAND + 0.18), polar(r, 0, h), 0.13, "timber", 12, r1=0.20, tone=0.3)
        m.cylinder(polar(r, 0, ISLAND), polar(r, 0, ISLAND + 0.20), 0.09, "brass", 12)
        with m.at(azimuth(0), move(r, h - 0.02, 0)):
            m.box((1.3, 0.16, 0.14), "timber", (0, 0, 0), 0.02)
    # Glass walls with fins, a lit core of timber behind them.
    for r in (39.5, 53.5):
        h = np.interp(r, low[:, 0], low[:, 1])
        for t in (-a, 0):
            with m.at(azimuth(t)):
                m.box((0.16, h - ISLAND, 0.05), "smoked", (r, (h + ISLAND) / 2, 0), 0.008, 1, 0.4)
        m.ring(r - 0.05, r + 0.05, ISLAND, ISLAND + 0.12, "smoked", -a, a, 3, 0.01, 0.4)
        m.ring(r - 0.04, r + 0.04, 7.3, 7.36, "smoked", -a, a, 3, 0.01, 0.4)
        m.lathe([(r + (0.6 if r < 45 else -0.6), h - 0.32), (r + (0.7 if r < 45 else -0.7), h - 0.32)], "lamp", -a, a, 3, 0.5)
    # Rooms between the two sides of the hall, clad in strips of timber, with passages between them.
    b = a * 0.80
    m.lathe([(46.2, ISLAND), (46.2, 8.2)], "battens", -b, b, 5, 0.6, "up")
    m.lathe([(43.6, 8.2), (43.6, ISLAND)], "battens", -b, b, 5, 0.4, "up")
    m.lathe([(46.5, 8.42), (43.3, 8.42)], "white", -b, b, 5, 0.5)
    m.ring(43.3, 46.5, 8.2, 8.42, "timber", -b - 0.2, b + 0.2, 5, 0.03, 0.5)
    m.ring(43.55, 46.25, ISLAND, ISLAND + 0.10, "smoked", -b - 0.03, b + 0.03, 5, 0.01, 0.5)
    for t in (-b, b):
        w = [[polar(r, t, y) for r in np.linspace(43.6, 46.2, 3)] for y in np.linspace(ISLAND, 8.2, 3)]
        m.grid(w, "battens", [[(y, r) for r in np.linspace(0, 2.6, 3)] for y in np.linspace(0, 3.6, 3)], 0.5, flip=t > 0)
    m.lathe([(46.62, 8.43), (46.54, 8.43)], "lamp", -b, b, 5, 0.5)
    # A lintel over each passage, with a light in it.
    m.ring(43.9, 45.9, 8.24, 8.40, "timber", b + 0.2, 2 * a - b - 0.2, 3, 0.02, 0.5)
    m.lathe([(44.4, 8.232), (45.4, 8.232)], "lamp", b + 0.5, 2 * a - b - 0.5, 3, 0.5)
    # Long seats towards the lagoon.
    for i in range(4):
        m.ring(49.0 + 0.17 * i, 49.155 + 0.17 * i, ISLAND + 0.40, ISLAND + 0.45, "timber", -a * 0.62, a * 0.62, 5, 0.012)
    for t in (-a * 0.5, 0, a * 0.5):
        with m.at(azimuth(t)):
            m.box((0.60, 0.40, 0.09), "smoked", (49.33, ISLAND + 0.2, 0), 0.015)
    # A lantern at the edge.
    with m.at(azimuth(a), move(61.6, ISLAND, 0)):
        lantern(m)
    return m


def hall_glass():
    a = 180 / 32
    m = Mesh(24)
    for r, h in ((53.5, 10.6), (39.5, 12.0)):
        m.lathe([(r, ISLAND + 0.1), (r, h)], "glass", -a, a, 4, 0.5)
    return m


def tower_sector():
    """One of 16: a rib, hoops, blades that glow."""
    a = 11.25
    m = Mesh(25)
    t = unit(np.gradient(RIB, axis=0))
    out = np.stack([t[:, 1], -t[:, 0]], 1)
    s = np.linspace(0, 1, len(RIB))
    deep = (1.7 * (1 - s) ** 1.3 + 0.42) * np.clip((1.03 - s) / 0.13, 0.12, 1)
    wide = (0.62 * (1 - s) + 0.20) * np.clip((1.03 - s) / 0.13, 0.3, 1)
    shape = np.array([(0.5, 0.30), (0.42, 0.46), (0.0, 0.5), (-0.42, 0.46), (-0.5, 0.30), (-0.34, -0.46), (0, -0.5), (0.34, -0.46)])
    loops = [[(p[0] + o[0] * d * v, p[1] + o[1] * d * v, w * u) for u, v in shape] for p, o, d, w in zip(RIB, out, deep, wide)]
    m.loft(loops, "panel", 0.5)
    # A line of light within each rib, and a lining of timber.
    for side in (1, -1):
        line = [(p[0] - o[0] * d * 0.50, p[1] - o[1] * d * 0.50, side * w * 0.30) for p, o, d, w in zip(RIB[5:-3], out[5:-3], deep[5:-3], wide[5:-3])]
        m.wire(line, 0.022, 5, "filament")
    lining = np.array([(p[0] - o[0] * d * 0.53, p[1] - o[1] * d * 0.53, 0) for p, o, d in zip(RIB, out, deep)])
    m.sweep(lining, [(-0.11, -0.03), (0.11, -0.03), (0.11, 0.03), (-0.11, 0.03), (-0.11, -0.03)], "timber", None, tone=0.5)
    m.box((3.0, 0.9, 1.5), "paving", (31.3, ISLAND + 0.2, 0), 0.10, 0)
    # Hoops.
    for y in np.r_[np.arange(20, 98, 6.5)]:
        r = rib_radius(y)
        m.ring(r - 0.10, r + 0.10, y - 0.06, y + 0.06, "metal", 0, 2 * a, 4, 0.02, 0.8)
    m.ring(rib_radius(99) - 0.45, rib_radius(99) + 0.45, 98.8, 99.3, "panel", 0, 2 * a, 4, 0.08, 0.5)
    m.ring(rib_radius(99) + 0.46, rib_radius(99) + 0.50, 98.95, 99.15, "brass", 0, 2 * a, 4, 0.01, 0.5)
    # Blades like those of a paper lantern, denser towards the middle of its height.
    y = 22.0
    while y < 97:
        r = rib_radius(y)
        tilt = 0.10
        m.arc([(r - 0.012 - tilt, y), (r + 0.012 - tilt, y), (r + 0.012 + tilt, y + 0.42), (r - 0.012 + tilt, y + 0.42)], "veil", 1.4, 2 * a - 1.4, 3, 0.5)
        y += 0.80 + 0.9 * (abs(y - 52) / 45) ** 2
    # The deck from which one boards.
    m.lathe([(18.4, BOARDING), (7.35, BOARDING)], "deck", 0, 2 * a, 4, 0.7)
    m.ring(7.16, 7.36, BOARDING - 0.25, BOARDING + 0.01, "brass", 0, 2 * a, 6, 0.01, 0.5)
    m.lathe([(7.2, BOARDING - 0.25), (12, BOARDING - 0.7), (18.4, BOARDING - 0.35)], "timber", 0, 2 * a, 4, 0.5, "up")
    m.ring(18.38, 18.55, BOARDING - 0.35, BOARDING + 0.02, "panel", 0, 2 * a, 4, 0.02, 0.5)
    for k in range(4):
        p = polar(18.3, (k + 0.5) * a / 2, BOARDING)
        m.cylinder(p, p + (0, 1.0, 0), 0.016, "brass", 6)
    m.tube([polar(18.3, t, BOARDING + 1.02) for t in np.linspace(0, 2 * a, 5)], 0.028, "timber", 8, caps=False)
    m.lathe([(18.1, BOARDING + 0.02), (18.16, BOARDING + 0.02)], "lamp", 1, 2 * a - 1, 4, 0.5, flip=True)
    return m


def middle():
    """The anchor, stairs, and the ends of the ring."""
    m = Mesh(26)
    m.lathe([(5.2, -2), (4.6, 0.4), (3.2, 1.3), (1.5, 1.7), (1.35, 2.6), (1.45, 2.75), (1.2, 2.9), (0.8, 2.9)], "metal", n=48, tone=0.4)
    m.ring(4.7, 5.0, 0.35, 0.55, "brass", n=48, bevel=0.03)
    for k in range(8):
        with m.at(azimuth(45 * k + 22.5)):
            m.cylinder((4.2, 0.7, 0), (12.5, 3.6, 0), 0.16, "metal", 12)
            m.cylinder((9.5, 2.55, 0), (12.5, 3.6, 0), 0.26, "metal", 14, bevel=0.03)
            m.cylinder((1.45, 2.3, 0), (2.9, 1.2, 0), 0.10, "brass", 10)
    m.ring(12.4, 12.75, ISLAND, ISLAND + 0.35, "paving", n=64, bevel=0.03)
    for k in range(48):
        p = polar(12.6, 7.5 * k, ISLAND + 0.35)
        m.cylinder(p, p + (0, 0.72, 0), 0.014, "brass", 6)
    m.tube([polar(12.6, t, ISLAND + 1.08) for t in np.linspace(0, 360, 73)[:-1]], 0.026, "timber", 8, closed=True)
    # Broad stairs up to the deck where one boards, to the east and the west.
    n = 54
    for a in (0, 180):
        with m.at(azimuth(a)):
            x = np.linspace(33.6, 18.6, n + 1)
            y = np.linspace(ISLAND, BOARDING, n + 1)
            for i in range(n):
                m.box((0.34, 0.05, 5.0), "timber", ((x[i] + x[i + 1]) / 2, y[i + 1] - 0.025, 0), 0.008, 2)
            for z in (-2.6, 2.6):
                m.sweep([(x[0] + 0.3, y[0] + 0.05, z), (x[-1], y[-1] - 0.05, z)], [(-0.05, -0.28), (0.05, -0.28), (0.05, 0.16), (-0.05, 0.16), (-0.05, -0.28)], "panel", (0, 1, 0), tone=0.5)
                m.tube([(x[0], y[0] + 1.0, z), (x[-1], y[-1] + 1.0, z)], 0.028, "timber", 8)
                for i in range(0, n + 1, 6):
                    m.cylinder((x[i], y[i], z), (x[i], y[i] + 1.0, z), 0.015, "brass", 6)
                m.sweep(
                    [(x[0], y[0] + 0.24, z * 0.985), (x[-1], y[-1] + 0.14, z * 0.985)],
                    [(-0.012, -0.012), (0.012, -0.012), (0.012, 0.012), (-0.012, 0.012), (-0.012, -0.012)],
                    "lamp",
                    (0, 1, 0),
                    tone=0.5,
                )
    # Heads of the breakwater beside the entrance, with a mast and a light each.
    for side, tone in ((-1, 0.05), (1, 0.95)):
        a = GAP + side * 8.43
        with m.at(azimuth(a), move(186.9, 0, 0)):
            t = np.radians(np.linspace(0, 180, 17)) * side
            loop = lambda r, y: [(r * np.cos(q), y, r * np.sin(q) * 0.75) for q in t]
            rows = [loop(12.0, -2), loop(13.3, 0.2), loop(13.5, 1.6), loop(13.3, 2.7)]
            m.grid(np.array(rows), "panel", None, 0.4, flip=side < 0)
            m.grid(np.array([loop(13.3, 2.7), loop(13.45, 2.95), loop(13.45, 4.0), loop(12.6, 4.0), loop(12.6, DECK)]), "paving", None, 0.5, flip=side < 0)
            m.grid(np.array([loop(12.6, DECK), loop(0.01, DECK)]), "deck", None, 0.5, flip=side < 0)
            m.cylinder((0, DECK, side * 3), (0, 16.0, side * 3), 0.24, "panel", 16, r1=0.10, tone=0.5)
            m.cylinder((0, 15.9, side * 3), (0, 16.9, side * 3), 0.34, "beacon", 16, bevel=0.05, tone=tone)
            m.cylinder((0, 16.9, side * 3), (0, 17.0, side * 3), 0.46, "metal", 20, bevel=0.03)
            m.cylinder((0, 15.75, side * 3), (0, 15.9, side * 3), 0.42, "brass", 20, bevel=0.03)
    # A jetty for the ferry, inside the entrance.
    for x0, z0, z1 in ((14, 63, 104), (-26, 63, 92)):
        m.box((3.4, 0.12, z1 - z0), "deck", (x0, 1.5, (z0 + z1) / 2), 0.02, 2, 0.5)
        for s in (-1, 1):
            m.box((0.12, 0.30, z1 - z0), "smoked", (x0 + s * 1.7, 1.42, (z0 + z1) / 2), 0.02, 2)
            for z in np.arange(z0 + 4, z1, 7.5):
                m.cylinder((x0 + s * 1.75, -2, z), (x0 + s * 1.75, 2.5, z), 0.14, "smoked", 10, bevel=0.03)
                m.cylinder((x0 + s * 1.75, 2.5, z), (x0 + s * 1.75, 2.54, z), 0.15, "brass", 10, bevel=0.01)
        for z in np.arange(z0 + 7.5, z1, 15):
            with m.at(move(x0 + 1.35, 1.56, z)):
                lantern(m, 0.4)
        for i in range(9):
            m.box((3.0, 0.08, 0.45), "timber", (x0, ISLAND - 0.36 * (i + 1) + 0.02, 62.9 + 0.42 * i), 0.01, 0)
    return m


BRIDGES = (30, 150, 270)


def bridge():
    """A causeway from the island to the ring, along x."""
    m = Mesh(27)
    x = np.linspace(64.2, 174.8, 24)
    y = np.interp(x, [64, 76, 160, 175], [ISLAND, 3.4, 3.2, DECK]) + 0.0
    m.grid(np.stack([np.stack([x, y, 0 * x + 2.1], 1), np.stack([x, y, 0 * x - 2.1], 1)], 0).transpose(1, 0, 2), "deck", None, 0.6)
    for s in (1, -1):
        m.sweep(np.stack([x, y - 0.14, 0 * x + s * 2.16], 1), [(-0.07, -0.26), (0.07, -0.26), (0.07, 0.20), (-0.07, 0.20), (-0.07, -0.26)], "panel", (0, 1, 0), tone=0.5)
        m.wire(np.stack([x, y + 0.03, 0 * x + s * 2.06], 1), 0.013, 5, "filament")
        m.tube(np.stack([x, y + 1.0, 0 * x + s * 2.12], 1), 0.03, "timber", 8, tone=0.4)
        m.tube(np.stack([x, y + 0.55, 0 * x + s * 2.12], 1), 0.008, "metal", 4, tone=0.4)
        for t in np.linspace(66, 173, 46):
            h = np.interp(t, x, y)
            m.cylinder((t, h, s * 2.12), (t, h + 1.0, s * 2.12), 0.016, "brass", 6)
    m.sweep(np.stack([x, y - 0.12, 0 * x], 1), [(-2.1, 0), (-0.7, -0.45), (0.7, -0.45), (2.1, 0), (-2.1, 0)], "panel", (0, 1, 0), tone=0.4)
    for t in np.linspace(76, 163, 7):
        h = np.interp(t, x, y) - 0.5
        for s in (1, -1):
            m.cylinder((t, -2, s * 1.4), (t, h, s * 0.6), 0.16, "panel", 12, r1=0.12)
    return m


def facing(x, y, z, towards=(0, 0)):
    """Puts something that faces +x there, so that it faces a point of the ground plan."""
    d = np.array(towards) - (x, z)
    return move(x, y, z) @ turn("y", -np.degrees(np.arctan2(d[1], d[0])))


def crowd():
    """Where people are at 05:22 in the morning: name -> places."""
    step = lambda i: DECK - 0.52 * (i + 1)
    on = lambda r, a, y, turned=0: facing(*polar(r, a, y)) @ turn("y", turned)

    def bridge(x, z, back=False, b=150):
        y = np.interp(x, [64, 76, 160, 175], [ISLAND, 3.4, 3.2, DECK])
        return azimuth(b) @ move(x, y, z) @ turn("y", 0 if back else 180)

    return {
        "woman": [on(177.45, 133.05, step(2), 6), on(62.9, 118, ISLAND, 170), on(181.6, 151.5, DECK), on(195.0, 214, DECK, 150), bridge(118, 0.35, b=30), on(62.6, 200, ISLAND, 180)],
        "man": [on(177.40, 133.33, step(2), -4), on(62.8, 118.9, ISLAND, 190), on(188.0, 80, DECK, 60), on(181.4, 230, DECK), on(181.5, 60, DECK, 10)],
        "child": [on(177.35, 133.19, step(2), 2), on(181.5, 151.25, DECK)],
        "sitter": [
            facing(*polar(49.05, 131, ISLAND - 0.05), towards=polar(80, 131)[[0, 2]]),
            facing(*polar(49.05, 70, ISLAND - 0.05), towards=polar(80, 74)[[0, 2]]),
            on(177.85, 128.6, step(3), 5),
            on(178.9, 142.4, step(2), -8),
            on(177.85, 30, step(3)),
            on(178.9, 205, step(2)),
        ],
        "walker": [bridge(101, -0.5), bridge(134, 0.4, True), bridge(90, 0.5, True, 30), on(189, 240, DECK, 88)],
        "lampman": [bridge(102.1, 0.35), bridge(152, -0.3)],
    }


def build():
    ring = [azimuth(k * 2 * A) for k in range(RING) if not gap(k * 2 * A)]
    beds = [azimuth(k * 2 * A) for k in range(0, RING, 2) if not gap(k * 2 * A) and min(abs((k * 2 * A - b + 180) % 360 - 180) for b in BRIDGES) > 4]

    def palms(seed):
        g = np.random.default_rng(seed)
        out = []
        for k in range(0, RING, 2):
            if gap(k * 2 * A) or min(abs((k * 2 * A - b + 180) % 360 - 180) for b in BRIDGES) < 4 or g.random() < 0.45:
                continue
            for _ in range(int(g.integers(1, 3))):
                a = k * 2 * A + g.uniform(-1.6, 1.6)
                p = polar(g.uniform(187.8, 189.8), a, DECK + 0.25)
                out.append(move(*p) @ turn("y", g.uniform(0, 360)) @ scale(g.uniform(0.85, 1.12)))
        return out

    plants = {45: (5.6, 39.4, 84.4, 118.1, 163.1, 196.9, 241.9, 286.9, 320.6), 51.8: (61, 129, 208, 265), 41: (151.5, 344)}
    pots = [move(*polar(r, a, ISLAND)) @ turn("y", a * 7) for r, angles in plants.items() for a in angles]
    figures = {
        "woman": people.woman(),
        "man": people.man(),
        "child": people.child(),
        "sitter": people.sitter(),
        "walker": people.man(85, "white", stride=0.21, look=12),
        "lampman": people.man(86, "indigo", stride=-0.18, look=8, lamp=True),
    }
    stand = lambda r, a, t, y=DECK: move(*polar(r, a, y)) @ azimuth(a) @ turn("y", t)
    bikes = [stand(195.6, a, 90 + g) for a, g in ((206, 3), (206.35, -2), (206.7, 4), (58, 0), (58.4, 5), (122, 2), (122.4, -3), (172, 1), (300, 4), (300.4, 0), (345, 2))]
    goods = [stand(183.6, 80.5, 20), stand(184.4, 99.5, -160), stand(60.6, 78, 60, ISLAND), stand(60.2, 114, 10, ISLAND), stand(184, 270, 35)]
    boats = [move(6.5, 0, 74) @ turn("y", 88), move(-30.5, 0, 76) @ turn("y", -86), move(-21.8, 0, 84) @ turn("y", 95), move(118, 0, 62) @ turn("y", 40), move(-60, 0, 330) @ turn("y", 15)]
    dense = lambda p: np.where(np.hypot(p[:, 0], p[:, 2]) > 195, 2.6, np.where(np.hypot(p[:, 0], p[:, 2]) < 182.2, 1.9, 2.6))
    hall = lambda p: np.where(p[:, 1] < 5, 1.9, np.where(p[:, 1] < 9.6, 2.4, 4.2))
    around16 = [azimuth(k * 22.5) for k in range(16)]
    around32 = [azimuth(k * 11.25) for k in range(32)]
    return [
        Part("ring", ring_sector(), ring, dense, sample=4),
        Part("beds", bed_sector(), beds, 1.5, sample=3),
        Part("palmA", quay.palm(31, 7.2, 1.3), palms(1), 2.0, sample=2),
        Part("palmB", quay.palm(32, 5.4, -0.9), palms(2), 2.0, sample=2),
        Part("island", island_sector(), around32, hall, sample=3),
        Part("hallGlass", hall_glass(), around32, 20, layer="glass", baked=False),
        Part("globes", quay.globes(), around32, 0.6, sample=3),
        Part("pots", quay.pot(), pots, 0.6),
        Part("tower", tower_sector(), around16, 1.8, sample=2),
        Part("middle", middle(), longest=2.0),
        Part("bridges", bridge(), [azimuth(b) for b in BRIDGES], 2.0),
        Part("dhonis", quay.dhoni(), boats, 1.0),
        Part("fisher", quay.fisher(), [move(700, 0, 500)], 1.0, scene=False),
        Part("ferry", quay.ferry(), [move(18.8, 0, 86) @ turn("y", -90)], 1.5),
        *[Part(name, figures[name], at, 0.5, sample=0) for name, at in crowd().items()],
        Part("bicycles", quay.bicycle(), bikes, 1.0),
        Part("goods", quay.quay_goods(), goods, 1.0),
        Part("kiosks", quay.kiosk(), [stand(192.5, a, 180) for a in (146, 24, 215, 318)], 0.7),
        Part("telescopes", quay.telescope(), [stand(182.9, a, 180) for a in (129.5, 160, 20, 340, 250)], 1.0),
        Part("buoys", quay.buoy(), [move(*polar(250, GAP - 7)), move(*polar(250, GAP + 7)), move(*polar(330, GAP - 5)), move(*polar(330, GAP + 5))], 1.0),
    ]


VIEWS = {
    "promenade": dict(eye=polar(189.0, 40, DECK + 1.7) + (0, 0, 0), to=polar(30, 60, 26), fov=60),
    "along": dict(eye=polar(192, 200, DECK + 1.7), to=polar(170, 170, 6), fov=60),
    "over": dict(eye=(260, 130, 330), to=(0, 18, 0), fov=45),
    "near": dict(eye=(52, 9, 95), to=(0, 24, 0), fov=60),
    "inside": dict(eye=(16.5, BOARDING + 1.7, 3), to=(0, BOARDING + 7, -4), fov=75),
    "people": dict(eye=polar(183.5, 133.2, DECK + 0.9), to=polar(176, 133.2, 3.0), fov=40),
    "walkers": dict(eye=polar(112, 150.6, 5.2), to=polar(101, 150, 4.2), fov=40),
    "life": dict(eye=polar(189.5, 209, DECK + 1.6), to=polar(195, 205.5, DECK + 0.6), fov=50),
    "tea": dict(eye=polar(187.6, 147.5, DECK + 1.6), to=polar(192.5, 146, DECK + 1.3), fov=50),
    "far": dict(eye=(900, 8, 1500), to=(0, 60, 0), fov=20),
}
if __name__ == "__main__":
    studio.main("port", build, VIEWS, sea=True)
