"""Small things along the way: the cradle at 23,750 km from which ships are let go, and the far end of the ribbon.

blender --background --factory-startup --python tools/blender/space.py"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio
from kit import Mesh, azimuth, move, polar, turn
from people import sitter
from quay import lantern
from shapes import along
from station import shuttle
from studio import Part


def cradle():
    """A ring around the ribbon with an arm along +x that holds a ship at x = 34. The origin is on the ribbon."""
    m = Mesh(71)
    m.ring(7.4, 9.2, -1.0, 1.0, "panel", n=64, bevel=0.2, tone=0.5)
    m.ring(9.18, 9.28, -0.12, 0.12, "brass", n=64, bevel=0.02)
    m.lathe([(7.36, -0.10), (7.36, 0.10)], "lamp", n=64, tone=0.4, flip=True)
    for k in range(8):
        with m.at(azimuth(45 * k)):
            m.cylinder((0.9, 6.5, 0), (7.6, 0.8, 0), 0.10, "ceramic", 8)
            m.cylinder((0.9, -6.5, 0), (7.6, -0.8, 0), 0.10, "ceramic", 8)
    for y in (-6.6, 6.6):
        m.ring(0.7, 1.15, y - 0.4, y + 0.4, "metal", n=32, bevel=0.08, tone=0.5)
    x = np.linspace(9.0, 30.0, 8)
    for y, z in ((1.0, 0.8), (1.0, -0.8), (-1.0, 0.8), (-1.0, -0.8)):
        m.cylinder((9.0, y, z), (30.0, y * 0.6, z * 0.6), 0.09, "ceramic", 8)
    for i, (a, b) in enumerate(zip(x, x[1:])):
        fa, fb = np.interp([a, b], [9, 30], [1, 0.6])
        for s in (-1, 1):
            m.wire([(a, s * fa, 0.8 * fa), (a, s * fa, -0.8 * fa)], 0.045)
            m.wire([(a, fa, s * 0.8 * fa), (a, -fa, s * 0.8 * fa)], 0.045)
            m.wire([(a, s * fa * (-1) ** i, 0.8 * s * fa), (b, -s * fb * (-1) ** i, 0.8 * s * fb)], 0.035)
    # Fingers that open.
    m.box((1.2, 1.8, 1.6), "metal", (30.4, 0, 0), 0.12)
    for s in (1, -1):
        m.sweep(
            [(30.8, 0, s * 0.8), (31.6, 0, s * 2.4), (33.4, 0, s * 2.85), (35.0, 0, s * 2.5)],
            [(-0.12, -0.35), (0.12, -0.35), (0.12, 0.35), (-0.12, 0.35), (-0.12, -0.35)],
            "ceramic",
            (0, 1, 0),
            tone=0.6,
        )
    m.ball((30.4, 1.1, 0), 0.12, "beacon", 10, tone=0.05)
    m.ball((30.4, -1.1, 0), 0.12, "beacon", 10, tone=0.95)
    for k in range(4):
        with m.at(azimuth(45 + 90 * k)):
            m.box((1.4, 1.2, 1.4), ("foil", "ceramic")[k % 2], (10.0, 0, 0), 0.1)
    # Cells, edge-on to nothing: they look along the plane of the sun.
    for s in (1, -1):
        m.cylinder((0, 0, s * 9), (0, 0, s * 13), 0.12, "metal", 8)
        m.box((7.0, 0.10, 16.0), "cells", (0, 0, s * 21), 0.03, 2)
        m.cylinder((0, 0, s * 13), (0, 0, s * 29), 0.09, "metal", 8)
    return m


def pavilion():
    """A room for one or two at the very end. Its ground is y = 0 and up is y; weight points outwards there."""
    m = Mesh(72)
    m.lathe([(0.9, -0.9), (4.6, -0.5), (5.2, -0.2), (5.2, 0.0)], "panel", n=48, tone=0.5)
    for i in range(8):
        r = 0.95 + i * 0.53
        m.ring(r, r + 0.52, -0.03, 0.0, "timber", n=48, bevel=0.004)
    m.ring(5.05, 5.24, 0.0, 0.10, "brass", n=48, bevel=0.01)
    m.lathe([(0.92, 0), (0.92, 3.2)], "timber", n=40, tone=0.4, grain="up")
    ribs, _ = along([(5.2, 0.05), (5.75, 1.2), (5.5, 2.6), (4.2, 3.7), (2.4, 4.2), (0.95, 4.3)], 16)
    for k in range(16):
        with m.at(azimuth(22.5 * k)):
            m.tube(np.stack([ribs[:, 0], ribs[:, 1], 0 * ribs[:, 0]], 1), 0.035, "brass", 6, tone=0.5)
    for i in (5, 10):
        m.tube([polar(ribs[i, 0], a, ribs[i, 1]) for a in np.linspace(0, 360, 49)[:-1]], 0.02, "brass", 6, closed=True)
    for a in (10, 130, 250):
        with m.at(azimuth(a), move(1.02, 3.05, 0)):
            m.box((0.10, 0.05, 0.10), "brass", (0, 0.03, 0), 0.01)
            m.box((0.07, 0.006, 0.07), "spot", (0.01, 0, 0), 0.002)
    # A bench, a lantern, somebody.
    for i in range(3):
        m.ring(2.62 + 0.15 * i, 2.75 + 0.15 * i, 0.46, 0.50, "timber", -32, 32, 14, 0.005)
    for a in (-26, 0, 26):
        with m.at(azimuth(a)):
            m.box((0.42, 0.44, 0.05), "smoked", (2.85, 0.24, 0), 0.01, 1)
    for a, r in ((44, 2.9), (170, 3.2), (-60, 4.4)):
        with m.at(move(*polar(r, a))):
            lantern(m, 0.05)
    with m.at(azimuth(9), move(3.05, 0, 0)):
        s = sitter(73, 14)
        for v, t, uv, mat, tone in zip(s.v, s.t, s.uv, s.mat, s.tone):
            m.v.append(v @ m.stack[-1][:3, :3].T + m.stack[-1][:3, 3])
            m.t.append(t - t.min() + m.count if len(t) else t)
            m.uv.append(uv), m.mat.append(mat), m.tone.append(tone)
            m.count += len(v)
    m.cylinder((0, 4.3, 0), (0, 9.0, 0), 0.5, "metal", 20, bevel=0.05)
    return m


def pavilion_glass():
    m = Mesh(74)
    ribs, _ = along([(5.2, 0.05), (5.75, 1.2), (5.5, 2.6), (4.2, 3.7), (2.4, 4.2), (0.95, 4.3)], 12)
    m.lathe(ribs, "glass", n=48, tone=0.5)
    return m


def harness():
    """The hoops that hold the sheaf of old climbers, whose middle is at y = 0."""
    m = Mesh(75)
    for y, r in ((-14, 14.5), (2.0, 15.6), (13, 13.0)):
        m.ring(r - 0.25, r + 0.25, y - 0.35, y + 0.35, "ceramic", n=72, bevel=0.06, tone=0.4)
        for k in range(6):
            a = 60 * k + 30
            m.wire([polar(0.8, a, y), polar(r, a, y)], 0.10, 8)
    m.lathe([(0.7, -30), (0.7, 30)], "foil", n=24, tone=0.4)
    m.ring(0.7, 1.6, -31, -30, "metal", n=32, bevel=0.1)
    return m


TURNED = turn("x", 180)


def build():
    return [
        Part("cradle", cradle(), longest=2.0),
        Part("ship", shuttle(), longest=1.5, motion="ship", baked_at=move(200, 0, 0)),
        Part("pavilion", pavilion(), [move(0, 40, 0) @ TURNED], 0.5),
        Part("pavilionGlass", pavilion_glass(), [move(0, 40, 0) @ TURNED], 9, layer="glass", baked=False),
        Part("harness", harness(), longest=3.0),
    ]


VIEWS = {
    "cradle": dict(eye=(48, 14, 34), to=(14, 0, 0), fov=45),
    "end": dict(eye=(9, 38.6, 6), to=(1.5, 38.4, 0), fov=60),
}
if __name__ == "__main__":
    studio.main("space", build, VIEWS)
