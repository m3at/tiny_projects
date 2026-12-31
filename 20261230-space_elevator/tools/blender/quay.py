"""What stands about in the port, and what grows and floats there."""

import numpy as np
from kit import Detail, Mesh, move, polar, turn, unit

DECK = 3.6
ISLAND = 4.6


def lantern(m, tall=0.62):
    m.box((0.34, 0.16, 0.34), "paving", (0, 0.08, 0), 0.02)
    m.box((0.12, tall, 0.12), "smoked", (0, 0.16 + tall / 2, 0), 0.01)
    y, s, h = 0.16 + tall, 0.15, 0.40
    m.box((0.36, 0.03, 0.36), "smoked", (0, y, 0), 0.006)
    for x in (-1, 1):
        for z in (-1, 1):
            m.box((0.022, h, 0.022), "smoked", (x * s, y + h / 2, z * s), 0.003, 1)
    for k in range(4):
        with m.at(turn("y", 90 * k)):
            m.grid([[(s - 0.004, t, z) for z in (-s, s)] for t in np.linspace(y + 0.015, y + h, 5)], "paper", [[(t + 0.02, z) for z in (-s, s)] for t in np.linspace(0, h, 5)], 0.5)
            m.box((0.012, 0.012, 2 * s), "smoked", (s, y + h * 0.36, 0), 0.002)
    m.box((0.46, 0.035, 0.46), "smoked", (0, y + h + 0.02, 0), 0.008)
    m.box((0.38, 0.03, 0.38), "brass", (0, y + h + 0.05, 0), 0.008)


def palm(seed, tall, bend):
    m = Mesh(seed)
    r = m.random
    s = np.linspace(0, 1, 12)
    trunk = np.stack([bend * s**1.6, tall * s, 0.12 * bend * np.sin(s * 5)], 1)
    ring = np.linspace(0, 2 * np.pi, 9)[:-1]
    radius = 0.19 - 0.07 * s + 0.10 * np.exp(-s * 14)
    loops = [[c + q * np.array([np.cos(-t), 0, np.sin(-t)]) for t in ring] for c, q in zip(trunk, radius)]
    m.loft(loops, "bark", 0.4)
    top = trunk[-1]
    for i in range(17):
        if not Detail.fine and i % 5 == 4:
            r.uniform(size=4)
            continue
        t = i * 2.399 + r.uniform(-0.2, 0.2)
        rise = np.interp(i, [0, 16], [1.25, -0.45]) + r.uniform(-0.1, 0.1)
        length = r.uniform(3.6, 4.6)
        d = np.array([np.cos(t), 0, np.sin(t)])
        q = np.linspace(0, 1, 9)
        droop = rise - q * 1.55
        step = np.stack([np.cos(droop), np.sin(droop)], 1) * length / 8
        line = np.concatenate([[[0, 0]], step[:-1].cumsum(0)])
        spine = top + d * line[:, :1] + np.array([0, 1, 0]) * line[:, 1:]
        side = np.array([-d[2], 0, d[0]])
        tone = r.uniform(0.2, 0.9)
        for sign in (1, -1):
            for j in range(1, 9):
                for f in (0.0, 0.5) if Detail.fine else (0.0,):
                    if j == 8 and f:
                        continue
                    k = j + f
                    c = np.array([np.interp(k, range(9), spine[:, n]) for n in range(3)])
                    ahead = unit(spine[min(j + 1, 8)] - spine[j - 1])
                    reach = 0.95 * np.sin(np.pi * min((k + 0.6) / 9.4, 1)) ** 0.6 + 0.1
                    out = unit(side * sign * 0.85 + ahead * 0.55) * reach
                    tip = c + out - np.array([0, 0.34 * reach, 0])
                    wide = ahead * (0.075 if Detail.fine else 0.13)
                    if not Detail.fine:
                        m.grid([[c - wide, c + wide], [tip - wide * 0.3, tip + wide * 0.3]], "leaf", None, tone)
                        continue
                    m.grid([[c - wide, c + wide], [(c + tip) / 2 + (0, 0.07, 0) - wide * 0.8, (c + tip) / 2 + (0, 0.07, 0) + wide * 0.8], [tip, tip + wide * 0.1]], "leaf", None, tone)
        m.tube(spine, 0.022, "leaf", 4, tone=0.9)
    for k in range(5):
        t = k * 1.3
        m.ball(top + (0.2 * np.cos(t), -0.22, 0.2 * np.sin(t)), 0.13, "bark", 8, tone=0.9)
    return m


def globes():
    """Lanterns of paper that hang in the hall, for a sector at azimuth 0."""
    m = Mesh(37)
    for r, t, y, size in ((50.6, -3.4, 8.35, 0.36), (51.4, 1.2, 7.75, 0.46), (48.6, 3.9, 8.7, 0.30), (41.8, -1.2, 9.1, 0.40), (40.9, 3.2, 8.5, 0.30)):
        top = np.interp(r, [33, 40, 52, 66], [13.0, 12.0, 10.75, 10.36])
        with m.at(move(*polar(r, t, y))):
            q = np.linspace(-np.pi / 2 + 0.25, np.pi / 2 - 0.25, 11)
            m.lathe(np.stack([size * np.cos(q) * (1 + 0.012 * (np.arange(11) % 2)), 0.82 * size * np.sin(q)], 1), "paper", n=20, tone=0.5)
            for s in (-1, 1):
                m.cylinder((0, s * 0.79 * size, 0), (0, s * 0.83 * size, 0), 0.26 * size, "smoked", 12)
            m.cylinder((0, 0.8 * size, 0), (0, top - y, 0), 0.006, "gasket", 4, caps=False)
    return m


def pot():
    """A large leafy plant in a pot of glazed clay."""
    m = Mesh(38)
    m.lathe([(0.01, 0), (0.30, 0.0), (0.42, 0.12), (0.46, 0.40), (0.42, 0.58), (0.45, 0.62), (0.43, 0.64), (0.39, 0.60), (0.39, 0.54)], "porcelain", n=28, tone=0.4)
    m.lathe([(0.39, 0.55), (0.01, 0.57)], "soil", n=16, tone=0.5)
    r = m.random
    for i in range(15):
        t, lean = i * 2.4, r.uniform(0.25, 1.0)
        tall = r.uniform(1.1, 2.1)
        d = np.array([np.cos(t), 0, np.sin(t)])
        side = np.array([-d[2], 0, d[0]])
        tip = d * lean * 0.85 + (0, 0.5 + tall * (1 - 0.35 * lean), 0)
        m.tube([(0, 0.5, 0), d * lean * 0.28 + (0, 0.5 + tall * 0.55, 0), tip], 0.012, "leaf", 5, tone=0.3)
        out = unit(d * 0.9 - np.array([0, 0.45 + 0.4 * lean, 0]))
        long, wide = r.uniform(0.5, 0.75), r.uniform(0.17, 0.25)
        q = np.linspace(0, 1, 6)
        w = wide * np.sin(np.pi * q**0.65) + 0.004
        spine = tip + out * (q * long)[:, None] - np.array([0, 0.16, 0]) * (q**2)[:, None]
        m.grid(np.stack([spine - side * w[:, None] + (0, 0.03, 0), spine, spine + side * w[:, None] + (0, 0.03, 0)], 1), "leaf", None, r.uniform(0.2, 0.9))
    return m


def hull(m, stations, mat, tone=0.5, n=9):
    """Skin between frames (x, half width, keel y, rim y, fullness), symmetrical in z, prow at +x."""
    rows = []
    for x, w, keel, rim, full in stations:
        t = np.linspace(-1, 1, 2 * n + 1)
        rows.append([(x, keel + (rim - keel) * abs(q) ** (1 + full), w * np.sign(q) * abs(q) ** (1 / (1 + full))) for q in t])
    m.grid(np.array(rows), mat, None, tone, flip=False)
    return np.array(rows)


def dhoni(m=None, skin="timber", inside="timber"):
    """A boat of the islands, with its high curved prow. The water is at y = 0."""
    m = m or Mesh(28)
    s = [
        (-5.2, 0.75, -0.02, 0.95, 0.8),
        (-4.0, 1.15, -0.35, 0.80, 0.9),
        (-2.0, 1.45, -0.50, 0.72, 1.0),
        (0.5, 1.48, -0.52, 0.74, 1.0),
        (2.8, 1.15, -0.45, 0.92, 0.8),
        (4.4, 0.62, -0.20, 1.30, 0.5),
        (5.3, 0.22, 0.35, 1.85, 0.2),
        (5.7, 0.05, 1.2, 2.6, 0.1),
    ]
    rows = hull(m, s, skin, 0.3)
    m.grid(rows[:, ::-1] * [1, 1, 0.94] + [0, 0.03, 0], inside, None, 0.6)
    for side in (0, -1):
        m.tube(rows[:, side] + [0, 0.02, 0], 0.05, "smoked", 6)
    m.tube([(5.62, 1.3, 0), (5.85, 2.3, 0), (5.7, 3.1, 0), (5.35, 3.55, 0)], 0.075, "smoked", 8)
    m.box((7.0, 0.05, 2.3), "deck", (-1.0, 0.28, 0), 0.01, 0)
    for x in (-3.2, -1.2, 0.9):
        m.box((0.35, 0.06, 2.5), "timber", (x, 0.66, 0), 0.015, 2)
    for x in (-3.9, -0.6):
        for z in (-1.0, 1.0):
            m.cylinder((x, 0.4, z), (x, 2.35, z * 0.95), 0.03, "smoked", 6)
    a = np.linspace(-1, 1, 7)
    m.grid([[(x, 2.62 - 0.27 * q * q, q * 1.25) for q in a] for x in (-4.3, -2.2, -0.2)], "oat", None, 0.6)
    m.grid([[(x, 2.60 - 0.27 * q * q, q * 1.25) for q in a[::-1]] for x in (-4.3, -2.2, -0.2)], "oat", None, 0.6)
    m.box((0.12, 0.2, 0.12), "paper", (-0.7, 2.18, 0), 0.01)
    return m


def fisher():
    """A larger one that goes out to sea, painted white, with a lamp on its mast and someone at the helm."""
    m = Mesh(39)
    with m.at(np.diag([1.36, 1.36, 1.36, 1.0])):
        dhoni(m, "white")
    m.cylinder((0, 0.3, 0), (0, 4.70, 0), 0.05, "smoked", 6)
    m.ball((0, 4.85, 0), 0.17, "lamp", 10)
    with m.at(move(-5.6, -0.4, 0.2)):
        m.lathe([(0.16, 0.85), (0.17, 1.35), (0.22, 1.85), (0.20, 2.10), (0.07, 2.22), (0.01, 2.24)], "indigo", n=10, tone=0.4)
        m.ball((0, 2.36, 0), 0.12, "skin", 8, tone=0.4)
    return m


def ferry():
    """A hydrofoil that rests at the jetty, 26 m long."""
    m = Mesh(29)
    s = [
        (-13, 2.5, 0.05, 1.9, 1.6),
        (-9, 2.8, -0.30, 1.9, 1.8),
        (0, 2.9, -0.42, 1.95, 1.6),
        (6, 2.3, -0.40, 2.05, 1.0),
        (10, 1.2, -0.22, 2.2, 0.4),
        (12.6, 0.30, 0.3, 2.35, 0.1),
        (13.3, 0.03, 1.2, 2.4, 0.05),
    ]
    hull(m, s, "ceramic", 0.6, 7)
    x = np.array([q[0] for q in s])
    rim = np.array([q[3] for q in s])
    w = np.array([q[1] for q in s])
    m.grid(np.stack([np.stack([x, rim, w], 1), np.stack([x, rim, -w], 1)], 1), "deck", None, 0.5)
    m.sweep(np.stack([x, rim - 0.12, w + 0.02], 1), [(-0.03, -0.07), (0.03, -0.07), (0.03, 0.07), (-0.03, 0.07), (-0.03, -0.07)], "brass", (0, 1, 0), tone=0.5)
    m.sweep(np.stack([x, rim - 0.12, -w - 0.02], 1), [(-0.03, -0.07), (0.03, -0.07), (0.03, 0.07), (-0.03, 0.07), (-0.03, -0.07)], "brass", (0, 1, 0), tone=0.5)
    # Cabin: a long loaf of glass under a thin white roof.
    t = np.linspace(-1, 1, 15)

    def loaf(x, w, h, y0=1.95):
        return [(x, y0 + h * (1 - abs(q) ** 3.2), w * np.sign(q) * abs(q) ** 0.8) for q in t]

    m.grid([loaf(-11, 1.9, 1.7), loaf(-10, 2.25, 2.1), loaf(-3, 2.35, 2.25), loaf(3, 2.05, 2.1), loaf(6.4, 1.3, 1.1), loaf(8.4, 0.4, 0.15)], "hall", None, 0.5)
    m.grid([[(x, y + 0.06, z * 0.92) for x, y, z in loaf(*q)][3:-3] for q in ((-11.4, 1.9, 1.8), (-10, 2.25, 2.12), (-3, 2.35, 2.28), (3, 2.05, 2.12), (4.6, 1.75, 1.75))], "ceramic", None, 0.7)
    for q in (-11, -8, -5, -2, 1, 3.6):
        k = np.array(loaf(q, np.interp(q, [-11, -10, -3, 3, 6.4], [1.9, 2.25, 2.35, 2.05, 1.3]) + 0.03, np.interp(q, [-11, -10, -3, 3, 6.4], [1.7, 2.1, 2.25, 2.1, 1.1]) + 0.03))
        m.tube(k, 0.045, "ceramic", 5, tone=0.6)
    m.cylinder((-7, 4.2, 0), (-7.4, 6.4, 0), 0.05, "metal", 8, r1=0.02)
    m.ball((-7.4, 6.45, 0), 0.08, "beacon", 10, tone=0.5)
    return m


def wheel(m, r, at):
    t = np.linspace(0, 2 * np.pi, 25)[:-1]
    m.tube(np.asarray(at) + np.stack([r * np.cos(t), r * np.sin(t), 0 * t], 1), 0.017, "gasket", 6, closed=True)
    m.tube(np.asarray(at) + np.stack([(r - 0.022) * np.cos(t), (r - 0.022) * np.sin(t), 0 * t], 1), 0.008, "metal", 5, closed=True)
    for k in range(9):
        a = 2 * np.pi * k / 9
        m.cylinder(np.asarray(at), np.asarray(at) + (r * np.cos(a), r * np.sin(a), 0), 0.0016, "metal", 3, caps=False)
    m.cylinder(np.asarray(at) - (0, 0, 0.05), np.asarray(at) + (0, 0, 0.05), 0.022, "metal", 8)


def bicycle():
    """Leans a little on its stand, along x."""
    m = Mesh(33)
    with m.at(turn("x", 7)):
        wheel(m, 0.335, (-0.52, 0.35, 0)), wheel(m, 0.335, (0.54, 0.35, 0))
        crank, seat, front = (-0.08, 0.30, 0), (-0.22, 0.80, 0), (0.36, 0.78, 0)
        for a, b, r in (
            (crank, seat, 0.017),
            (seat, front, 0.015),
            (crank, front, 0.018),
            ((-0.52, 0.35, 0), crank, 0.011),
            ((-0.52, 0.35, 0), seat, 0.009),
            (front, (0.54, 0.35, 0), 0.014),
            (front, (0.32, 0.98, 0), 0.013),
            (seat, (-0.25, 0.92, 0), 0.013),
        ):
            m.cylinder(a, b, r, "ceramic", 8, tone=0.6)
        m.tube([(0.24, 1.02, -0.27), (0.32, 1.02, -0.16), (0.33, 0.99, 0), (0.32, 1.02, 0.16), (0.24, 1.02, 0.27)], 0.012, "metal", 6)
        for z in (-0.25, 0.25):
            m.cylinder((0.25, 1.02, z), (0.19, 1.02, z * 1.12), 0.017, "timber", 8)
        m.box((0.26, 0.05, 0.15), "smoked", (-0.27, 0.94, 0), 0.02)
        m.box((0.30, 0.20, 0.36), "timber", (0.52, 0.86, 0), 0.02, tone=0.7)
        m.cylinder((-0.08, 0.30, -0.02), (-0.08, 0.30, 0.02), 0.085, "metal", 14)
        m.box((0.34, 0.02, 0.14), "metal", (-0.56, 0.74, 0), 0.006)
    m.cylinder((-0.10, 0.28, -0.03), (-0.02, 0.0, -0.17), 0.010, "metal", 6)
    return m


def quay_goods():
    """Crates, coils of rope, a lifebuoy: what stands about where boats land."""
    m = Mesh(34)
    r = m.random
    for x, y, z, a, b in ((0, 0, 0, 0.9, 0.62), (0.98, 0, 0.1, 0.8, 0.55), (0.25, 0.62, 0.05, 0.75, 0.5), (0.1, 0, 0.95, 0.7, 0.6)):
        with m.at(move(x, y, z), turn("y", r.uniform(-9, 9))):
            m.box((a * 0.96, b * 0.94, 0.66), "smoked", (0, b / 2, 0), 0.01)
            for k in range(4):
                for s in (-1, 1):
                    m.box((a, b / 4 - 0.02, 0.024), "timber", (0, b * (k + 0.5) / 4, s * 0.34), 0.004, 0)
                    m.box((0.024, b / 4 - 0.02, 0.66), "timber", (s * a / 2, b * (k + 0.5) / 4, 0), 0.004, 2)
            for k in range(5):
                m.box((a, 0.022, 0.12), "timber", (0, b, -0.27 + 0.135 * k), 0.004, 0)
    t = np.linspace(0, 2 * np.pi * 6, 130)
    m.tube(np.stack([-0.9 + (0.20 + 0.14 * np.sin(t / 6 * 0.5) ** 2) * np.cos(t), 0.03 + t / (2 * np.pi) * 0.038, 0.35 + 0.30 * np.sin(t)], 1), 0.020, "oat", 6, tone=0.8)
    with m.at(move(-1.7, 0, 0)):
        m.box((0.07, 1.35, 0.07), "smoked", (0, 0.67, 0), 0.008, 1)
        t = np.linspace(0, 2 * np.pi, 21)[:-1]
        m.tube(np.stack([0 * t + 0.09, 1.02 + 0.29 * np.cos(t), 0.29 * np.sin(t)], 1), 0.055, "ceramic", 10, closed=True, tone=0.9)
        for a in range(4):
            m.box((0.125, 0.125, 0.08), "brass", (0.09, 1.02 + 0.29 * np.cos(a * np.pi / 2 + 0.78), 0.29 * np.sin(a * np.pi / 2 + 0.78)), 0.03)
    return m


def kiosk():
    """Tea, under an umbrella with the ribs of the lantern."""
    m = Mesh(35)
    m.box((0.7, 0.95, 2.0), "smoked", (0, 0.50, 0), 0.02, 1)
    for k in range(9):
        m.box((0.03, 0.86, 0.17), "timber", (0.36, 0.50, -0.86 + 0.215 * k), 0.006, 1)
    m.box((0.95, 0.045, 2.2), "timber", (0.05, 1.0, 0), 0.012, 2, 0.5)
    m.cylinder((-0.55, 0, 0), (-0.55, 3.0, 0), 0.035, "smoked", 10)
    n = 16
    for k in range(n):
        a0, a1 = 2 * np.pi * k / n, 2 * np.pi * (k + 1) / n
        ring = lambda r, y, a: (-0.55 + r * np.cos(a), y, r * np.sin(a))
        rows = [(0.06, 3.02), (0.7, 2.86), (1.4, 2.62), (2.0, 2.34)]
        am = (a0 + a1) / 2
        for mat, lift, flip in (("veil", 0.0, True), ("oat", 0.012, False)):
            m.grid([[ring(r, y + lift, a0), ring(r * 0.985, y + lift - 0.03 * r / 2, am), ring(r, y + lift, a1)] for r, y in rows], mat, None, 0.6, flip=flip)
        m.tube([ring(r, y - 0.012, a0) for r, y in rows], 0.010, "smoked", 5)
    for z in (-0.7, 0.05):
        with m.at(move(0.1, 1.022, z)):
            m.lathe([(0.001, 0), (0.07, 0), (0.105, 0.035), (0.11, 0.09), (0.09, 0.13), (0.04, 0.145), (0.001, 0.16)], "metal", n=20, tone=0.1)
    for k in range(6):
        m.cylinder((0.25, 1.022, 0.35 + 0.1 * k), (0.25, 1.09, 0.35 + 0.1 * k), 0.034, "porcelain", 12, r1=0.038)
    m.box((0.16, 0.24, 0.16), "paper", (-0.30, 2.15, 0.45), 0.02)
    for z in (-1.5, 1.6):
        with m.at(move(0.9, 0, z)):
            m.cylinder((0, 0.0, 0), (0, 0.42, 0), 0.13, "smoked", 14, r1=0.10)
            m.cylinder((0, 0.42, 0), (0, 0.46, 0), 0.19, "timber", 20, bevel=0.01)
    return m


def telescope():
    """Points up, along the ribbon, for a height of 1.4 m."""
    m = Mesh(36)
    m.cylinder((0, 0, 0), (0, 0.03, 0), 0.20, "brass", 24, bevel=0.008)
    m.cylinder((0, 0.02, 0), (0, 1.08, 0), 0.055, "ceramic", 16, r1=0.04, tone=0.5)
    m.ball((0, 1.12, 0), 0.075, "brass", 16)
    with m.at(move(0, 1.18, 0), turn("z", 48)):
        m.cylinder((-0.42, 0.03, 0), (0.12, 0.03, 0), 0.055, "ceramic", 18, bevel=0.006, tone=0.6)
        m.cylinder((0.10, 0.03, 0), (0.52, 0.03, 0), 0.075, "ceramic", 18, bevel=0.008, tone=0.6)
        m.cylinder((0.50, 0.03, 0), (0.54, 0.03, 0), 0.080, "brass", 18, bevel=0.006)
        m.cylinder((-0.52, 0.03, 0), (-0.42, 0.03, 0), 0.030, "brass", 14, bevel=0.005)
    return m


def buoy():
    m = Mesh(30)
    m.lathe([(0.01, -0.6), (0.9, -0.5), (1.15, 0.0), (1.0, 0.45), (0.3, 0.7), (0.22, 2.4), (0.01, 2.4)], "panel", n=20, tone=0.4)
    m.cylinder((0, 2.4, 0), (0, 2.75, 0), 0.16, "beacon", 12, bevel=0.03, tone=0.5)
    m.cylinder((0, 2.75, 0), (0, 2.8, 0), 0.22, "brass", 12, bevel=0.01)
    return m
