"""The lounge of the climber: what one sees from inside."""

from functools import partial

import numpy as np
import watcher
from belongings import (
    book,
    coat,
    crane,
    crayon,
    cup,
    drawing,
    notebook,
    pen,
    slipper,
    table,
    teapot,
    throw,
)
from cabin import BOWL, HALF, IN, OUT, SECTORS, STEP, WINDOW, glass
from kit import Mesh, azimuth, frame, move, polar, turn, unit
from studio import Part


def slab(m, r0, r1, y, mat, a0, a1, n=3, edge=0.002, deep=0.012, tone=None):
    """A board of a floor, curved around the axis."""
    m.lathe([(r1, y - deep), (r1, y - edge), (r1 - edge, y), (r0 + edge, y), (r0, y - edge), (r0, y - deep)], mat, a0, a1, n, m.random.random() if tone is None else tone)


def room_sector():
    """What one sees from inside: floor, frames, rail, ceiling."""
    m = Mesh(2)
    # Boards around the core, with staggered joints.
    rows = np.linspace(1.5, IN - 0.05, 17)
    for i, (r0, r1) in enumerate(zip(rows, rows[1:])):
        joint = m.random.uniform(-HALF * 0.8, HALF * 0.8) if i % 2 else None
        gap = np.degrees(0.0012 / r0)
        cuts = [-HALF, HALF] if joint is None else [-HALF, joint, HALF]
        for k, (a0, a1) in enumerate(zip(cuts, cuts[1:])):
            slab(m, r0 + 0.0012, r1 - 0.0012, 0.0, "timber", a0 + gap * (k > 0), a1 - gap * (k < len(cuts) - 2), 4 if joint is None else 2)
    # What shows in the joints.
    for r0, r1, a0, a1 in ((1.42, IN - 0.02, -HALF, HALF), (OUT + 0.03, 5.36, -HALF, HALF), (IN - 0.03, OUT + 0.04, WINDOW + 0.2, HALF), (IN - 0.03, OUT + 0.04, -HALF, -WINDOW - 0.2)):
        m.lathe([(r1, -0.011), (r0, -0.011)], "gasket", a0, a1, 3, 0.5)
    # Between the windows, boards that point outwards.
    for side in (1, -1):
        edge = WINDOW + 0.45
        for i in range(3):
            a0 = HALF - (HALF - edge) * i / 3
            a1 = HALF - (HALF - edge) * (i + 1) / 3
            a0, a1 = a1 + 0.012, a0 - 0.012
            if side < 0:
                a0, a1 = -a1, -a0
            m.lathe([(OUT + 0.06, -0.012), (OUT + 0.06, -0.002), (OUT + 0.058, 0), (IN - 0.045, 0), (IN - 0.047, -0.002), (IN - 0.047, -0.012)], "timber", a0, a1, 1, None, "up")
    for r0, r1 in ((OUT + 0.062, OUT + 0.17), (OUT + 0.172, OUT + 0.27)):
        slab(m, r0, r1, 0.0, "timber", -HALF, HALF, 6)
    # A curb at the foot of the glass, with a slot for warm air.
    m.ring(5.325, 5.40, -0.01, 0.07, "smoked", -HALF, HALF, 6, 0.006, 0.5)
    m.lathe([(5.415, 0.071), (5.41, 0.074), (5.33, 0.074), (5.327, 0.068)], "brass", -HALF, HALF, 6, 0.5)
    # Frame of the window in the floor.
    for sign in (1, -1):
        a = sign * (WINDOW + 0.2)
        p0, p1 = polar(IN - 0.03, a, -0.006), polar(OUT + 0.03, a, -0.006)
        d = unit(p1 - p0)
        with m.at(frame(d, (0, 1, 0), np.cross(d, (0, 1, 0)), (p0 + p1) / 2)):
            m.box((np.linalg.norm(p1 - p0) + 0.03, 0.022, 0.036), "brass", bevel=0.003, tone=0.5)
    for r in (IN - 0.018, OUT + 0.018):
        m.ring(r - 0.018, r + 0.018, -0.017, 0.005, "brass", -WINDOW - 0.2, WINDOW + 0.2, 5, 0.003, 0.5)
    # A post of smoked timber with an inlay of brass in front of each joint of the panes.
    y = np.linspace(0.07, 2.62, 10)
    path = np.stack([glass(y) - 0.03, y, 0 * y], 1)
    with m.at(azimuth(HALF)):
        section = np.array([(-0.017, 0.028), (-0.017, -0.07), (-0.010, -0.078), (0.010, -0.078), (0.017, -0.07), (0.017, 0.028)])
        m.sweep(path, np.concatenate([section, section[:1]]), "smoked", (1, 0, 0), tone=0.4)
        inlay = path - [0.080, 0, 0]
        m.sweep(inlay, [(-0.005, 0.004), (-0.005, -0.004), (0.005, -0.004), (0.005, 0.004), (-0.005, 0.004)], "brass", (1, 0, 0), tone=0.5)
        # Stanchion of the rail, which leans like the glass.
        m.tube([(5.33, 0.07, 0), (5.27, 0.45, 0), (5.225, 0.80, 0), (5.205, 0.885, 0)], 0.011, "brass", 10, tone=0.4)
        m.cylinder((5.335, 0.068, 0), (5.335, 0.082, 0), 0.028, "brass", 14, bevel=0.003)
    # The rail: a soft oval of timber upon a strip of brass.
    a = np.linspace(0, 2 * np.pi, 15)
    oval = [(5.2 + 0.036 * np.cos(t), 0.912 + 0.024 * np.sin(t)) for t in a[:-1]]
    m.arc(oval, "timber", -HALF, HALF, 8, 0.35)
    m.ring(5.19, 5.21, 0.878, 0.892, "brass", -HALF, HALF, 8, 0.003, 0.5)
    m.tube([polar(5.27, x, 0.45) for x in np.linspace(-HALF, HALF, 7)], 0.005, "brass", 6, tone=0.5, caps=False)
    # Ceiling: slats that fan out from a hidden light.
    low, high = lambda r: 2.415 + (r - 3.25) * 0.066, 0.07
    for k in range(16):
        a = -HALF + (k + 0.5) * STEP / 16
        p0, p1 = polar(3.27, a, low(3.27) + high / 2), polar(6.52, a, low(6.52) + high / 2)
        d = unit(p1 - p0)
        side = np.cross(d, (0, 1, 0))
        with m.at(frame(d, unit(np.cross(side, d)), unit(side), (p0 + p1) / 2)):
            m.box((np.linalg.norm(p1 - p0), high, 0.026), "timber", bevel=0.004)
    m.lathe([(3.1, 2.52), (4.5, 2.585), (6.6, 2.735)], "smoked", -HALF, HALF, 6, 0.3, "up")
    m.ring(6.50, 6.56, 2.615, 2.74, "smoked", -HALF, HALF, 8, 0.006, 0.5)
    # Small lamps between the slats, towards the windows.
    for a, r in ((0, 5.35), (HALF * 0.99, 4.6)):
        with m.at(azimuth(a), move(r, low(r), 0)):
            m.cylinder((0, 0.006, 0), (0, 0.075, 0), 0.040, "brass", 16, caps=False, tone=0.5)
            m.lathe([(0.001, 0.014), (0.032, 0.014)], "spot", n=12, tone=0.5)
            m.lathe([(0.040, 0.006), (0.032, 0.006), (0.032, 0.014)][::-1], "brass", n=16, tone=0.5)
    # Trough of the light: its lip hides the lamp from below.
    m.lathe([(2.78, 2.40), (3.13, 2.40), (3.15, 2.41), (3.15, 2.455), (3.135, 2.455), (3.12, 2.42), (3.0, 2.42)], "white", -HALF, HALF, 6, 0.5)
    m.lathe([(2.98, 2.425), (2.98, 2.485)], "lamp", -HALF, HALF, 6, 0.5)
    m.lathe([(2.96, 2.52), (3.12, 2.52)], "white", -HALF, HALF, 6, 0.5)
    return m


def afar_sector():
    """The lounge as it looks from more than 70 m away."""
    m = Mesh(90)
    for r0, r1, a0, a1 in ((1.45, IN, -HALF, HALF), (OUT, 5.4, -HALF, HALF), (IN, OUT, WINDOW, HALF), (IN, OUT, -HALF, -WINDOW)):
        m.lathe([(r1, 0), (r0, 0)], "timber", a0, a1, 2, 0.5, "up")
    m.lathe([(3.2, 2.43), (4.6, 2.50), (6.56, 2.66)], "timber", -HALF, HALF, 2, 0.4, "up")
    m.lathe([(1.45, 2.42), (3.15, 2.40)], "white", -HALF, HALF, 2, 0.5)
    m.lathe([(2.98, 2.425), (2.98, 2.485)], "lamp", -HALF, HALF, 2, 0.5)
    m.lathe([(1.45, 0), (1.45, 2.42)], "smoked", -HALF, HALF, 2, 0.6, "up")
    m.ring(5.16, 5.24, 0.88, 0.94, "timber", -HALF, HALF, 2, 0.01, 0.4)
    m.ring(2.80, 3.25, 0.36, 0.50, "indigo", -HALF, HALF, 2, 0.01, 0.4)
    with m.at(azimuth(HALF)):
        path = np.stack([glass(np.linspace(0.07, 2.62, 5)) - 0.05, np.linspace(0.07, 2.62, 5), np.zeros(5)], 1)
        m.sweep(path, [(-0.017, 0.05), (-0.017, -0.05), (0.017, -0.05), (0.017, 0.05), (-0.017, 0.05)], "smoked", (1, 0, 0), tone=0.4)
    return m


def panes():
    m = Mesh(3)
    y = np.linspace(0.05, 2.74, 13)
    m.lathe(np.stack([glass(y), y], 1), "glass", -HALF + 0.12, HALF - 0.12, 8, 0.5, "around")
    m.lathe([(np.interp(s, BOWL.s, BOWL.line[:, 0]), np.interp(s, BOWL.s, BOWL.line[:, 1])) for s in np.interp(np.linspace(IN, OUT, 5), BOWL.line[:, 0], BOWL.s)], "glass", -WINDOW, WINDOW, 5, 0.5)
    r = np.linspace(OUT, IN, 7)
    a = np.linspace(-WINDOW, WINDOW, 7)
    pts = np.array([[polar(x, t, -0.006) for t in a] for x in r])
    uv = np.array([[(x - (IN + OUT) / 2, np.radians(t) * x) for t in a] for x in r])
    m.grid(pts, "floorglass", uv, 0.5)
    return m


def core_sector():
    """Battens of timber around the shaft."""
    m = Mesh(4)
    m.lathe([(1.40, 0.0), (1.40, 2.42)], "gasket", -HALF, HALF, 3, 0.4)
    for k in range(12):
        with m.at(azimuth(-HALF + (k + 0.5) * STEP / 12)):
            m.box((0.05, 2.33, 0.030), "timber", (1.43, 1.225, 0), 0.004, 1)
    m.ring(1.40, 1.47, 0.0, 0.06, "brass", -HALF, HALF, 4, 0.004, 0.5)
    m.ring(1.40, 1.47, 2.39, 2.44, "smoked", -HALF, HALF, 4, 0.004, 0.5)
    return m


def core_slot():
    """A slot in the core through which the ribbon shows."""
    m = Mesh(5)
    w = 0.40
    for k in (0, 1, 10, 11):
        with m.at(azimuth(-HALF + (k + 0.5) * STEP / 12)):
            m.box((0.05, 2.33, 0.030), "timber", (1.43, 1.225, 0), 0.004, 1)
    for s in (1, -1):
        m.box((0.12, 2.33, 0.012), "brass", (1.42, 1.225, s * (w / 2 + 0.006)), 0.003, 1)
        m.box((0.03, 2.33, 0.06), "gasket", (1.40, 1.225, s * (w / 2 + 0.04)), 0.003, 1)
    m.box((0.12, 0.10, w), "smoked", (1.42, 0.11, 0), 0.004)
    m.box((0.12, 0.012, w), "brass", (1.42, 0.166, 0), 0.003)
    m.box((0.12, 0.10, w), "smoked", (1.42, 2.34, 0), 0.004)
    m.ring(1.40, 1.47, 0.0, 0.06, "brass", -HALF, HALF, 4, 0.004, 0.5)
    m.ring(1.40, 1.47, 2.39, 2.44, "smoked", -HALF, HALF, 4, 0.004, 0.5)
    return m


def slot_glass():
    m = Mesh(6)
    m.grid([[(1.41, y, z) for z in (-0.2, 0.2)] for y in (0.17, 2.29)], "glass", [[(z, y) for z in (0.3, 0.7)] for y in (0.17, 2.29)], 0.9)
    return m


def fittings():
    """What there is only one of inside: the shaft, stairs, ceiling, furniture."""
    m = Mesh(7)
    # The shaft, with strips of light that show the ribbon.
    m.lathe([(1.36, 2.6), (1.36, -1.5)], "smoked", 0, 360, 48, 0.4, "up")
    for k in range(4):
        with m.at(azimuth(45 + 90 * k)):
            m.box((0.02, 2.3, 0.035), "lamp", (1.33, 1.2, 0), 0.004, tone=0.2)
            for s in (1, -1):
                m.box((0.05, 2.4, 0.01), "smoked", (1.32, 1.2, s * 0.05), 0.002)
    # Inner ceiling, open above the stairs.
    a0, a1 = 98, 236
    m.lathe([(1.40, 2.44), (2.81, 2.403)], "white", a1, 360 + a0, 40, 0.5)
    m.ring(2.74, 2.80, 2.395, 2.62, "smoked", a0, a1, 24, 0.004, 0.5)
    for a in (a0, a1):
        with m.at(azimuth(a)):
            m.box((1.36, 0.22, 0.05), "smoked", (2.1, 2.51, 0), 0.005, 0)
    m.lathe([(2.80, 2.62), (2.80, 4.55)], "white", a0, a1, 24, 0.5, flip=True)
    m.lathe([(1.40, 2.44), (1.40, 4.6)], "white", a0 - 4, a1 + 4, 24, 0.5)
    m.lathe([(1.40, 4.6), (2.80, 4.6)], "white", a0 - 1, a1 + 1, 24, 0.5)
    # The well is closed at both ends; at the upper one a door leads to the berths.
    for a, flip in ((a0, True), (a1, False)):
        w = [[polar(r, a, y) for r in np.linspace(1.38, 2.82, 4)] for y in np.linspace(2.42, 4.62, 5)]
        m.grid(w, "white", None, 0.5, flip=flip)
    with m.at(azimuth(a1 - 0.6), move(2.10, 2.80, 0)):
        m.box((0.74, 1.62, 0.03), "timber", (0, 0.81, 0), 0.006, 1, 0.5)
        m.box((0.86, 1.70, 0.02), "smoked", (0, 0.83, 0.012), 0.005, 1)
        m.cylinder((-0.27, 0.78, -0.015), (-0.27, 0.78, -0.06), 0.014, "brass", 10)
    m.ring(1.44, 2.74, 2.76, 2.80, "timber", a1 - 13, a1, 4, 0.005, 0.5, "up")
    m.lathe([(2.70, 4.52), (2.79, 4.52)], "lamp", a0, a1, 24, 0.5)
    # Stairs: treads out of the core, hung from thin rods.
    for k in range(14):
        a, y = 102 + 9.3 * k, 0.2 * (k + 1)
        m.ring(1.44, 2.62, y - 0.045, y, "timber", a - 4.9, a + 4.9, 3, 0.005, None, "up")
        p = polar(2.55, a, 0)
        m.cylinder(p + (0, y - 0.05, 0), p + (0, 2.62 + 0.2, 0), 0.007, "brass", 6, tone=0.5, caps=False)
        m.cylinder(p + (0, y - 0.058, 0), p + (0, y - 0.045, 0), 0.016, "brass", 10, tone=0.5)
    m.tube([polar(2.55, 102 + 9.3 * k, 0.2 * (k + 1) + 0.9) for k in np.linspace(0, 6.6, 24)], 0.017, "timber", 10)
    # Benches that face outwards, their backs to the core.
    for start in (24, -66, 248):
        a0, a1 = start, start + 44
        for i in range(4):
            r = 2.80 + i * 0.118
            m.ring(r, r + 0.108, 0.385, 0.42, "timber", a0, a1, 16, 0.006)
        m.ring(2.84, 3.20, 0.425, 0.505, "indigo", a0 + 0.8, a1 - 0.8, 24, 0.028)
        for i in range(3):
            y = 0.60 + i * 0.09
            m.arc([(2.74 - i * 0.014, y), (2.765 - i * 0.014, y), (2.752 - i * 0.014, y + 0.07), (2.727 - i * 0.014, y + 0.07)], "timber", a0, a1, 16)
        for a in np.linspace(a0 + 3, a1 - 3, 4):
            with m.at(azimuth(a)):
                m.box((0.40, 0.012, 0.03), "brass", (3.0, 0.378, 0), 0.002)
                for x in (2.84, 3.17):
                    m.cylinder((x, 0, 0), (x, 0.38, 0), 0.011, "brass", 8)
                m.tube([(2.83, 0.38, 0), (2.75, 0.62, 0), (2.715, 0.86, 0)], 0.009, "brass", 6)
        m.ring(2.90, 2.92, 0.36, 0.372, "lamp", a0 + 4, a1 - 4, 12, 0.002, 0.1)
    # A blanket, folded. What lies loose is apart, in `loose`.
    with m.at(azimuth(-31), move(3.02, 0.505, 0)):
        for i in range(3):
            m.box((0.31 - 0.006 * i, 0.022, 0.42 - 0.008 * i), "oat", (0.004 * (i % 2), 0.012 + 0.0225 * i, 0), 0.010, 2, 0.3 + 0.1 * i)
    # Lanterns of paper upon the floor.
    for a, r in ((14, 2.99), (-76, 2.99), (300, 2.2), (75.5, 2.99)):
        with m.at(move(*polar(r, a)), turn("y", 20 - a)):
            lantern(m)
    # A small table: a cup, a pot of tea.
    with m.at(move(*polar(3.75, -58))):
        table(m)
    # A shelf on the rail in front of the pane, with a cup and a notebook.
    m.ring(4.99, 5.245, 0.938, 0.958, "timber", -10.6, -3.0, 8, 0.004, 0.6)
    for a in (-9.4, -4.2):
        with m.at(azimuth(a)):
            m.box((0.20, 0.008, 0.02), "brass", (5.135, 0.935, 0), 0.002)
    # Coats on hooks, one of them small, and an umbrella.
    with m.at(azimuth(33.75)):
        m.box((0.022, 0.05, 1.00), "smoked", (1.468, 1.78, 0), 0.004, 2)
        for z in np.linspace(-0.4, 0.4, 5):
            m.tube([(1.475, 1.79, z), (1.52, 1.775, z), (1.545, 1.79, z), (1.548, 1.815, z)], 0.0055, "brass", 6)
            m.ball((1.549, 1.82, z), 0.009, "brass", 8)
        coat(m, 0.20, 1.77, 1.02, "indigo")
        coat(m, -0.20, 1.77, 0.56, "oat", 0.66)
        with m.at(move(1.535, 0, -0.40), turn("x", 3)):
            m.cylinder((0, 0.92, 0), (0, 1.58, 0), 0.010, "smoked", 8, r1=0.032)
            m.cylinder((0, 1.58, 0), (0, 1.66, 0), 0.020, "brass", 8, r1=0.008)
            m.tube([(0, 1.66, 0), (0, 1.74, 0), (0.0, 1.785, 0.02), (0.0, 1.79, 0.05), (0, 1.76, 0.07)], 0.008, "timber", 8)
    # Chest of drawers beside the stairs, with a bowl and a branch.
    with m.at(azimuth(80), move(1.76, 0, 0)):
        for i in range(4):
            for j in range(2):
                m.box((0.02, 0.185, 0.40), "smoked", (0.285, 0.14 + 0.195 * i, -0.205 + 0.41 * j), 0.004, 2)
                m.cylinder((0.293, 0.17 + 0.195 * i, -0.205 + 0.41 * j), (0.312, 0.17 + 0.195 * i, -0.205 + 0.41 * j), 0.011, "brass", 10, bevel=0.002)
        m.box((0.56, 0.80, 0.84), "smoked", (0, 0.43, 0), 0.005, 1, 0.5)
        m.box((0.60, 0.028, 0.88), "timber", (0, 0.845, 0), 0.005, 2, 0.5)
        with m.at(move(0.05, 0.859, 0.18)):
            m.lathe([(0.04, 0), (0.06, 0.004), (0.075, 0.05), (0.06, 0.12), (0.030, 0.17), (0.026, 0.20), (0.033, 0.215)], "porcelain", n=24, tone=0.4)
            for i in range(5):
                t = i * 1.9
                tip = np.array([0.16 * np.cos(t), 0.52 + 0.05 * i, 0.16 * np.sin(t)])
                m.tube([(0, 0.05, 0), (0.02 * np.cos(t), 0.24, 0.02 * np.sin(t)), tip * [0.6, 0.72, 0.6], tip], 0.003, "smoked", 5)
                for j in range(9):
                    f = 0.45 + 0.06 * j
                    c = tip * [f, 0.45 + 0.55 * f, f]
                    d = unit(np.array([np.cos(j * 2.4 + t), 0.5, np.sin(j * 2.4 + t)]))
                    side = unit(np.cross(d, (0, 1, 0))) * 0.012
                    m.grid([[c, c], [c + d * 0.03 - side, c + d * 0.03 + side], [c + d * 0.07, c + d * 0.07]], "leaf")
    return m


def lantern(m):
    s, h = 0.105, 0.36
    for x in (-1, 1):
        for z in (-1, 1):
            m.box((0.012, h + 0.05, 0.012), "smoked", (x * s, (h + 0.05) / 2, z * s), 0.002, 1)
    for y in (0.05, h + 0.02):
        for k in range(4):
            with m.at(turn("y", 90 * k)):
                m.box((0.010, 0.012, 2 * s), "smoked", (s, y, 0), 0.002)
    for k in range(4):
        with m.at(turn("y", 90 * k)):
            m.grid([[(s - 0.004, y, z) for z in np.linspace(-s, s, 4)] for y in np.linspace(0.055, h + 0.015, 6)], "paper", None, 0.5)
            m.box((0.006, 0.006, 2 * s), "smoked", (s - 0.002, 0.2, 0), 0.001)
    m.box((2 * s, 0.01, 2 * s), "smoked", (0, 0.045, 0), 0.002)


# How far each lies from the first, to the side and along, how it is turned, and its colour.
CRAYONS = [(0, 0, 12, 0.1), (0.018, 0.022, -20, 0.5), (-0.024, 0.030, 50, 0.9)]


def loose():
    """Things that begin to float without weight: what draws them, and where they lie."""
    top = move(*polar(3.75, -58, 0.495))
    return {
        "cups": (cup, [move(*polar(5.19, -4.35, 0.958)), top @ move(0.10, 0, 0.06)]),
        "notebook": (notebook, [move(*polar(5.13, -8.9, 0.958)) @ turn("y", 97)]),
        "pen": (pen, [move(*polar(5.10, -8.6, 0.979)) @ turn("y", 80)]),
        "drawing": (drawing, [move(*polar(5.115, -5.75, 0.958)) @ turn("y", -96)]),
        **{f"crayon{i}": (partial(crayon, tone=tone), [move(*polar(5.07, -3.75, 0.958)) @ move(x, 0, z) @ turn("y", t)]) for i, (x, z, t, tone) in enumerate(CRAYONS)},
        "craneFree": (partial(crane, tone=0.1), [top @ move(0.02, 0.031, 0.15)]),
        "teapot": (teapot, [top @ move(-0.06, 0, -0.04)]),
        "book": (book, [azimuth(33) @ move(3.05, 0.507, 0) @ turn("y", 24)]),
        "slippers": (slipper, [azimuth(42) @ move(3.34, 0, -0.075) @ turn("y", -4), azimuth(42) @ move(3.34, 0, 0.06) @ turn("y", 6)]),
        "throw": (throw, [azimuth(-31) @ move(3.02, 0.572, 0)]),
    }


# Where the cranes hang: height, and how far from the ribbon and to the side, as x and z.
CRANES = [(1.115, 5.50, -0.49, 0.1, 150), (1.215, 5.58, -0.665, 0.5, 205), (1.36, 5.64, -0.86, 0.9, 170)]


def cranes():
    """By their threads, from the ceiling: each a part of its own that turns."""
    out = []
    for i, (y, x, z, tone, heading) in enumerate(CRANES):
        m = Mesh(76 + i)
        crane(m, tone)
        thread = Mesh(86 + i)
        thread.cylinder((0, -0.004, 0), (0, 2.60 - y, 0), 0.0006, "white", 4, caps=False, tone=0.5)
        for name, mesh in (("crane", m), ("thread", thread)):
            out.append(Part(f"{name}{i}", mesh, [move(x, y, z) @ turn("y", heading)], 0.3, layer="room", motion="crane"))
    return out


# Where the child kneels in the first night: at the glass towards the north-east.
WATCHER = azimuth(63.5 - 90) @ move(watcher.AT, 0, 0)
PIVOT = polar(5.50, 8.6, 2.06)


def pendulum_frame():
    """The rods stand behind the plane in which the bob swings, wider and wider as weight fades."""
    m = Mesh(8)
    x = 0.05
    with m.at(move(*PIVOT), azimuth(8.6)):
        for z in (-0.17, 0.17):
            m.cylinder((x, -1.12, z), (x, 0.50, z), 0.0055, "brass", 10, tone=0.6)
            m.cylinder((x, -1.135, z), (x, -1.12, z), 0.011, "brass", 12, bevel=0.002)
            m.tube([(x, -1.10, z), (-0.10, -1.12, z), (-0.28, -1.135, z)], 0.005, "brass", 8)
        m.box((0.012, 0.012, 0.352), "brass", (x, 0.012, 0), 0.003, tone=0.6)
        m.box((0.075, 0.016, 0.03), "brass", (x / 2, 0.012, 0), 0.004, tone=0.4)
        m.box((0.05, 0.012, 0.36), "smoked", (x, -1.075, 0), 0.003)
        # A scale, with a finer mark for each degree and a longer one for every fifth.
        t = np.radians(np.linspace(-26, 26, 40))
        r = 0.985
        m.sweep(
            np.stack([0 * t + x - 0.008, -r * np.cos(t), r * np.sin(t)], 1), [(-0.010, -0.0015), (0.010, -0.0015), (0.010, 0.0015), (-0.010, 0.0015), (-0.010, -0.0015)], "brass", (0, 1, 0), tone=0.7
        )
        for k in range(-25, 26):
            long = 0.016 if k % 5 == 0 else 0.009
            with m.at(turn("x", -k)):
                m.box((0.002, long, 0.0016), "gasket", (x - 0.018, -r + 0.004 + long / 2, 0), 0.0003)
    return m


def pendulum():
    """Hangs from its own origin and swings about x."""
    m = Mesh(9)
    m.cylinder((0, 0, 0), (0, -0.80, 0), 0.0028, "brass", 8, tone=0.3)
    m.cylinder((-0.014, 0, 0), (0.014, 0, 0), 0.006, "brass", 10)
    with m.at(move(0, -0.86, 0)):
        t = np.linspace(-np.pi / 2, np.pi / 2, 17)
        with m.at(turn("z", 90)):
            m.lathe(np.stack([0.062 * np.cos(t) + 1e-5, 0.024 * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 1.15], 1), "brass", n=48, tone=0.5)
            m.lathe([(0.060, -0.004), (0.0645, -0.003), (0.0645, 0.003), (0.060, 0.004)], "brass", n=48, tone=0.2)
        m.cylinder((0, 0.050, 0), (0, 0.082, 0), 0.0065, "brass", 12, bevel=0.002)
        m.cylinder((0, -0.062, 0), (0, -0.098, 0), 0.004, "brass", 10, r1=0.0006)
    return m


def drawn(draw, seed):
    m = Mesh(seed)
    draw(m)
    return m


def lounge():
    """All parts of it. Sectors repeat; there is one of everything else."""
    grain = lambda p: np.where(np.hypot(p[:, 0], p[:, 2]) < 3.6, 0.2, 0.28)
    slots = SECTORS[::4]
    rest = [s for k, s in enumerate(SECTORS) if k % 4]
    floating = [Part(name, drawn(draw, 60 + i), at, 0.3, layer="room", motion="float") for i, (name, (draw, at)) in enumerate(loose().items())]
    return [
        Part("room", room_sector(), SECTORS, grain, layer="room", sample=1),
        Part("afar", afar_sector(), SECTORS, 0.8, layer="room", scene=False),
        Part("core", core_sector(), rest, 0.3, layer="room"),
        Part("slots", core_slot(), slots, 0.3, layer="room"),
        Part("fittings", fittings(), longest=0.3, layer="room"),
        *floating,
        *cranes(),
        Part("watcher", watcher.body(), [WATCHER], 1.0, layer="room", motion="breath", baked=False, scene=False),
        Part("watcherHead", watcher.head(), [WATCHER @ move(*watcher.NECK)], 1.0, layer="room", motion="glance", baked=False, scene=False),
        Part("pendulumFrame", pendulum_frame(), longest=0.3, layer="room"),
        Part("pendulum", pendulum(), [move(*PIVOT) @ azimuth(8.6)], 0.3, layer="room", motion="pendulum"),
        Part("panes", panes(), SECTORS, 0.6, layer="glass", baked=False),
        Part("slotGlass", slot_glass(), slots, 1, layer="glass", baked=False),
    ]
