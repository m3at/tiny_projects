"""What people left lying about in the lounge. Each stands on its origin."""

import numpy as np
from kit import unit


def cup(m):
    m.lathe([(0.001, 0.002), (0.022, 0.002), (0.024, 0.006), (0.034, 0.03), (0.0375, 0.055), (0.0375, 0.072), (0.0362, 0.0735), (0.0350, 0.072), (0.0345, 0.052)], "porcelain", n=44, tone=0.6)
    m.lathe([(0.0350, 0.0595), (0.0335, 0.058), (0.0001, 0.058)], "water", n=28, tone=0.8)


def book(m):
    for s in (-1, 1):
        x = np.linspace(0, 0.13, 7)
        y = 0.004 + 0.022 * np.exp(-(((x - 0.03) / 0.045) ** 2)) * (x > 0.0) + 0.006 * (1 - x / 0.13)
        pts = np.array([[(s * a, b, z) for z in (-0.095, 0, 0.095)] for a, b in zip(x, y)])
        m.grid(pts, "white", None, 0.5, flip=s > 0)
        m.box((0.135, 0.003, 0.198), "indigo", (s * 0.067, 0.0015, 0), 0.001, 2, 0.4)
        m.grid([[(s * 0.13, h, z) for z in (-0.095, 0.095)] for h in (0.003, y[-1])], "white", None, 0.4)


def slipper(m):
    a = np.linspace(0, 2 * np.pi, 21)[:-1]
    o = np.stack([0.128 * np.cos(a), (0.041 + 0.007 * np.cos(a)) * np.sin(a)], 1)
    m.plate(o, 0.012, "oat", 0.003, 0.7)
    t = np.linspace(0, np.pi, 9)
    m.grid([[(x, 0.012 + h * np.sin(b), -w * np.cos(b)) for b in t] for x, w, h in ((-0.005, 0.043, 0.050), (0.045, 0.046, 0.045), (0.09, 0.038, 0.032), (0.12, 0.018, 0.012))], "indigo", None, 0.6)


def table(m):
    m.cylinder((0, 0, 0), (0, 0.014, 0), 0.15, "brass", 32, bevel=0.004)
    m.cylinder((0, 0.01, 0), (0, 0.47, 0), 0.012, "brass", 12)
    m.cylinder((0, 0.47, 0), (0, 0.495, 0), 0.24, "timber", 40, bevel=0.007, tone=0.4)


def coat(m, z, top, long, mat, size=1.0):
    """Hangs by its collar from a hook on the core of the lounge, `z` to the side of the middle, `top` high."""
    t = np.linspace(0, 2 * np.pi, 25)[:-1]
    loops = []
    for f, deep, wide in ((1.0, 0.055, 0.195), (0.72, 0.052, 0.180), (0.40, 0.058, 0.190), (0.16, 0.060, 0.200), (0.07, 0.052, 0.165), (0.025, 0.036, 0.075), (0.0, 0.022, 0.030)):
        r = 1 + 0.16 * f * (np.sin(5 * t + 1) + 0.5 * np.sin(9 * t + 2 * f))
        loops.append(np.stack([1.545 + 0.012 * f + deep * size * r * np.cos(t), np.full(24, top - long * f), z + wide * size * r * np.sin(t)], 1))
    m.loft(loops, mat, 0.45)
    for s in (1, -1):
        p = np.array([(1.55, top - 0.12 * size, z + s * 0.165 * size), (1.565, top - 0.40 * size, z + s * 0.225 * size), (1.575, top - 0.70 * size, z + s * 0.215 * size)])
        m.tube(np.stack([np.interp(np.linspace(0, 2, 7), range(3), p[:, k]) for k in range(3)], 1), 0.045 * size, mat, 10, tone=0.5)


def drawing(m):
    """What a child saw from here, in crayon: `DRAWING` in surfaces.wgsl."""
    u, v = np.linspace(0, 1, 9), np.linspace(0, 1, 7)
    lift = lambda a, b: 0.0016 + 0.012 * max(a - 0.72, 0) ** 2 * 12 * (0.4 + b) + 0.004 * max(0.2 - b, 0) * 5
    for off, flip in ((0.0004, True), (0.0, False)):
        m.grid([[((a - 0.5) * 0.21, lift(a, b) + off, (b - 0.5) * 0.148) for b in v] for a in u], "drawing", [[(a, b) for b in v] for a in u], 0.5, flip=flip)


def crayon(m, tone):
    m.cylinder((-0.034, 0.0042, 0), (0.030, 0.0042, 0), 0.0042, "crayon", 8, tone=tone)
    m.cylinder((0.030, 0.0042, 0), (0.040, 0.0042, 0), 0.0036, "crayon", 8, r1=0.001, tone=tone)


def crane(m, tone):
    """Folded from a square of paper, 11 cm from wing to wing, hung by its back, which is at the origin. It flies to +x."""

    def face(*points):
        p = np.array(points)
        for lift, order in ((0.0, 1), (0.0003, -1)):
            normal = unit(np.cross(p[1] - p[0], p[2] - p[0]))
            u = unit(p[1] - p[0])
            uv = np.stack([(p - p[0]) @ u, (p - p[0]) @ np.cross(normal, u)], 1) + 1
            m.add(p - normal * lift, [(0, i, i + 1)[::order] for i in range(1, len(p) - 1)], "folded", uv, tone)

    for s in (1, -1):
        # Half of the body, a wing that is bent once, half of the neck and tail.
        face((0.026, -0.006, 0), (0.0, -0.030, s * 0.0065), (-0.026, -0.006, 0))
        face((0.024, -0.006, s * 0.001), (0.013, 0.012, s * 0.030), (-0.013, 0.012, s * 0.030), (-0.024, -0.006, s * 0.001))
        face((0.013, 0.012, s * 0.030), (0.002, 0.014, s * 0.060), (-0.013, 0.012, s * 0.030))
        face((0.006, -0.026, s * 0.004), (0.026, -0.006, s * 0.0015), (0.050, 0.026, 0), (0.046, 0.026, 0))
        face((-0.006, -0.026, s * 0.004), (-0.026, -0.006, s * 0.0015), (-0.055, 0.030, 0))
        face((0.050, 0.026, 0), (0.046, 0.026, 0), (0.066, 0.013, s * 0.0015))


def notebook(m):
    m.box((0.205, 0.004, 0.145), "indigo", (0, 0.003, 0), 0.0015, tone=0.3)
    m.box((0.200, 0.012, 0.139), "white", (0.001, 0.011, 0), 0.002, tone=0.5)
    m.box((0.205, 0.003, 0.145), "indigo", (0, 0.019, 0), 0.0012, tone=0.3)


def pen(m):
    m.cylinder((-0.068, 0.0038, 0), (0.068, 0.0038, 0), 0.0038, "brass", 10)
    m.cylinder((0.068, 0.0038, 0), (0.080, 0.0038, 0), 0.0036, "gasket", 10, r1=0.0008)


def teapot(m):
    m.lathe([(0.001, 0), (0.05, 0), (0.075, 0.025), (0.082, 0.06), (0.068, 0.095), (0.035, 0.108), (0.034, 0.112), (0.028, 0.118), (0.001, 0.122)], "metal", n=28, tone=0.1)
    m.ball((0, 0.129, 0), 0.009, "brass", 10)
    m.tube([(0.076, 0.045, 0), (0.105, 0.065, 0), (0.122, 0.10, 0)], 0.009, "metal", 8, tone=0.1)
    t = np.linspace(0.2, np.pi - 0.2, 12)
    m.tube(np.stack([0.07 * np.cos(t), 0.085 + 0.10 * np.sin(t), 0 * t], 1), 0.0045, "brass", 6)


def throw(m):
    """The top layer of the blanket, one corner of which comes loose."""
    m.box((0.292, 0.022, 0.396), "oat", (0, 0.011, 0), 0.010, 2, 0.6)
    m.box((0.300, 0.026, 0.05), "indigo", (0, 0.012, 0.08), 0.010, 0, 0.8)
