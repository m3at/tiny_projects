"""The climber: src/things/DESIGN.md has its sizes.

blender --background --factory-startup --python tools/blender/climber.py"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio
from cabin import BOWL, DOME, HALF, IN, OUT, SECTORS, STEP, WINDOW, glass
from kit import Mesh, azimuth, move, polar, turn, unit
from lounge import lounge
from shapes import Shell
from studio import Part


def rounded(w, h, r, n=5):
    """Outline of a rounded rectangle around the origin, counterclockwise."""
    c = np.linspace(0, np.pi / 2, n)
    out = []
    for q, (x, y) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        a = c + q * np.pi / 2
        out += [(x * (w / 2 - r) + r * np.cos(t), y * (h / 2 - r) + r * np.sin(t)) for t in a]
        if q % 2 == 0:  # Long sides have to follow the curve of what they lie on.
            out += [(x * t, y * h / 2) for t in np.linspace(w / 2 - r, r - w / 2, 9)[1:-1]]
    return np.array(out)


def shell_sector():
    """What one sees from outside: tiles, eave, slit of a berth, bowl."""
    m = Mesh(1)
    # Tiles of the dome in rows, above a dark layer that shows in the joints.
    m.lathe(DOME.line[::20] - [0.0, 0.03], "gasket", -HALF, HALF, 4, 0.5)
    rows = np.array([0.02, 0.36, 0.98, 1.5, 2.15, 2.8, 3.5, 4.2, DOME.length - 0.02])
    for i, (s0, s1) in enumerate(zip(rows, rows[1:])):
        r = DOME.radius((s0 + s1) / 2)
        gap = np.degrees(0.004 / r)
        count = 1 if i in (0, 1) or i > 5 else 2
        width = STEP / count
        for k in range(count):
            a = -HALF + k * width
            m.tile(DOME.swapped, s0 + 0.004, s1 - 0.004, a + gap, a + width - gap, "ceramic", 0.03, 0.007, 3, 8 // count, None)
    # The slit of a sleeping berth, framed in brass.
    s, w, h = (rows[1] + rows[2]) / 2, 1.5, 0.34
    p, n = DOME(0.0, s)
    _, q = DOME(0.0, s + 0.01)
    up = unit(np.cross(n, (0, 0, 1)))
    up = up if up[1] > 0 else -up

    def on(outline, lift):
        a = np.degrees(outline[:, 0] / DOME.radius(s))
        base, normal = DOME(a, s + outline[:, 1])
        return base + normal * lift

    o = rounded(w, h, 0.16, 6)
    inner = rounded(w - 0.07, h - 0.07, 0.13, 6)
    ring = lambda q: np.concatenate([q, q[:1]])
    m.grid(np.stack([ring(on(o, 0.02)), ring(on(o * [1, 1], 0.062)), ring(on(o * 0.985, 0.068)), ring(on(inner, 0.066)), ring(on(inner, 0.036))]), "brass", None, 0.5, flip=False)
    centre = np.repeat(on(np.zeros((1, 2)), 0.036), len(inner) + 1, 0)
    half = on(np.concatenate([inner, inner[:1]]) * [0.5, 0.2], 0.036)
    flat = np.concatenate([inner, inner[:1]])
    m.grid(np.stack([ring(on(inner, 0.036)), half, centre]), "berth", np.stack([flat, flat * [0.5, 0.2], flat * 0]) + 5, None)
    # Eave: a shadow gap, a brass drip edge and a ceramic brow.
    m.lathe([(6.56, 2.735), (6.80, 2.72), (6.83, 2.74)], "ceramic", -HALF, HALF, 8, 0.4)
    m.lathe([(6.83, 2.725), (6.865, 2.72), (6.885, 2.74), (6.885, 2.79), (6.865, 2.805)], "brass", -HALF, HALF, 8, 0.4)
    m.lathe([(6.85, 2.80), (6.90, 2.83), (6.935, 2.90), (6.94, 3.02), (6.925, 3.10), (6.89, 3.145), (6.82, 3.16)], "ceramic", -HALF + 0.03, HALF - 0.03, 8)
    # Bowl with a funnel to the window in the floor.
    s_in, s_out = (np.interp(r, BOWL.line[:, 0], BOWL.s) for r in (IN, OUT))

    def skin(s0, s1, a0, a1, nu, nv, mat="dark"):
        gap = 0.004
        a = np.degrees(gap / BOWL.radius((s0 + s1) / 2))
        m.tile(BOWL.swapped, s0 + gap, s1 - gap, a0 + a, a1 - a, mat, 0.02, 0.006, nu, nv)

    skin(0, s_in * 0.5, -HALF, HALF, 3, 4)
    skin(s_in * 0.5, s_in - 0.03, -HALF, HALF, 3, 4)
    skin(s_out + 0.03, BOWL.length, -HALF, HALF, 2, 6, "ceramic")
    for a0, a1 in ((WINDOW + 0.35, HALF), (-HALF, -WINDOW - 0.35)):
        for k in range(2):
            skin(s_in + (s_out - s_in) * k / 2, s_in + (s_out - s_in) * (k + 1) / 2, a0, a1, 3, 2)
    r = np.linspace(IN, OUT, 7)
    y = np.interp(r, BOWL.line[:, 0], BOWL.line[:, 1]) - 0.03
    side = lambda a: np.stack([polar(r, a, y), polar(r, a, np.full(7, -0.035))]).transpose(0, 2, 1)
    m.grid(side(WINDOW), "dark", None, 0.5)
    m.grid(side(-WINDOW), "dark", None, 0.5, flip=True)
    m.lathe([(IN, -0.035), (IN, y[0])], "dark", -WINDOW, WINDOW, 5, 0.5, flip=False)
    m.lathe([(OUT, y[-1]), (OUT, -0.035)], "dark", -WINDOW, WINDOW, 5, 0.5, flip=True)
    # The rim of the funnel, brass.
    corners = np.array(
        [
            polar(rr, a, np.interp(rr, BOWL.line[:, 0], BOWL.line[:, 1]) - 0.03)
            for rr, a in [(IN, a) for a in np.linspace(-WINDOW, WINDOW, 6)]
            + [(x, WINDOW) for x in r[1:-1]]
            + [(OUT, a) for a in np.linspace(WINDOW, -WINDOW, 6)]
            + [(x, -WINDOW) for x in r[1:-1][::-1]]
        ]
    )
    m.tube(corners, 0.014, "brass", 6, closed=True)
    # The edge below the panes.
    m.lathe([(5.33, -0.14), (5.40, -0.10), (5.425, -0.05), (5.42, 0.0), (5.37, 0.012)], "brass", -HALF, HALF, 8, 0.6)
    # Fins between the panes, outside.
    y = np.linspace(0.0, 2.73, 12)
    path = np.stack([glass(y) + 0.012, y, 0 * y], 1)
    with m.at(azimuth(HALF)):
        m.sweep(path, [(-0.012, -0.03), (0.012, -0.03), (0.009, 0.055), (0.004, 0.06), (-0.004, 0.06), (-0.009, 0.055), (-0.012, -0.03)], "brass", (1, 0, 0))
    return m


def fins_sector():
    """Radiators and truss of the neck."""
    m = Mesh(10)
    outline = np.array([(2.12, 6.14), (3.05, 5.98), (3.55, 6.0), (3.78, 6.22), (3.80, 7.05), (3.66, 7.38), (3.35, 7.56), (2.12, 7.62)])
    for a in (-HALF / 2, HALF / 2):
        with m.at(azimuth(a), turn("x", -90), move(0, 0, 0)), m.at(move(0, -0.011, 0)):
            m.plate(np.stack([outline[:, 0], outline[:, 1]], 1) * [1, 1], 0.022, "radiator", 0.004)
        with m.at(azimuth(a)):
            for y in (6.3, 7.45):
                m.cylinder((1.92, y, 0), (2.2, y, 0), 0.02, "metal", 8)
    for y in (6.3, 7.45):
        m.tube([polar(2.0, a, y) for a in np.linspace(-HALF, HALF, 5)], 0.045, "brass", 10, caps=False, tone=0.4)
    for s in (1, -1):
        m.cylinder(polar(1.72, -HALF * s, 5.85), polar(1.72, HALF * s, 7.95), 0.035, "metal", 8)
    m.cylinder(polar(1.72, HALF, 5.85), polar(1.72, HALF, 7.95), 0.05, "metal", 10)
    m.lathe([(1.45, 5.8), (1.45, 8.1)], "foil", -HALF, HALF, 3, 0.4)
    m.lathe([(2.75, 5.86), (2.72, 5.93), (2.3, 6.0), (1.4, 6.02)], "ceramic", -HALF + 0.05, HALF - 0.05, 4)
    # The ring that carries the petals.
    m.ring(1.70, 2.52, 7.93, 8.25, "metal", -HALF, HALF, 4, 0.02, 0.4)
    m.lathe([(2.53, 7.90), (2.60, 7.94), (2.62, 8.09), (2.60, 8.24), (2.53, 8.28)], "ceramic", -HALF + 0.05, HALF - 0.05, 4)
    m.lathe([(2.615, 8.065), (2.63, 8.07), (2.63, 8.11), (2.615, 8.115)], "brass", -HALF, HALF, 4, 0.4)
    m.lathe([(2.53, 8.28), (1.2, 8.30)], "dark", -HALF, HALF, 4, 0.4)
    # Light that washes up the frame, behind a lip.
    m.ring(2.40, 2.46, 8.28, 8.40, "ceramic", -HALF, HALF, 4, 0.01, 0.4)
    m.lathe([(2.36, 8.325), (2.30, 8.325)], "lamp", -HALF, HALF, 4, 0.4)
    return m


def hinge():
    """One of eight, at azimuth 0; the petal turns about (2.9, 8.1)."""
    m = Mesh(11)
    for z in (-0.17, 0.17):
        with m.at(move(0, 0, z), turn("x", -90), move(0, -0.028, 0)):
            m.plate([(2.50, 7.92), (2.72, 7.94), (2.98, 8.02), (3.02, 8.12), (2.96, 8.20), (2.80, 8.24), (2.50, 8.26)], 0.056, "metal", 0.008, 0.6)
    m.cylinder((2.9, 8.1, -0.24), (2.9, 8.1, 0.24), 0.042, "brass", 16, bevel=0.006)
    for z in (-0.12, 0.12):
        m.cylinder((2.2, 8.55, z), (2.62, 8.42, z), 0.045, "metal", 12, bevel=0.005)
        m.cylinder((2.60, 8.427, z), (2.86, 8.345, z), 0.024, "brass", 10)
    m.box((0.25, 0.26, 0.34), "metal", (2.22, 8.42, 0), 0.02)
    return m


def handrail():
    m = Mesh(12)
    s = np.linspace(0.12, DOME.length - 0.15, 22)
    p, n = DOME(np.full(22, HALF), s)
    m.tube(np.concatenate([p[:1] + n[:1] * 0.03, p + n * 0.13, p[-1:] + n[-1:] * 0.03]), 0.014, "brass", 8, tone=0.6)
    for i in range(1, 21, 4):
        m.cylinder(p[i], p[i] + n[i] * 0.13, 0.011, "brass", 8)
        m.cylinder(p[i] + n[i] * 0.028, p[i] + n[i] * 0.045, 0.030, "metal", 10, bevel=0.004)
    return m


def dock():
    """The ring at the bottom that meets the port and the station."""
    m = Mesh(13)
    m.lathe([(1.15, -1.40), (1.15, -2.22), (1.22, -2.26), (1.72, -2.26), (1.78, -2.22), (1.80, -2.0), (1.94, -1.94), (1.98, -1.86), (1.98, -1.52), (2.06, -1.42)], "metal", n=64, tone=0.5)
    m.lathe([(1.30, -2.265), (1.36, -2.285), (1.48, -2.285), (1.54, -2.265)], "brass", n=64, tone=0.5)
    m.lathe([(1.985, -1.75), (2.0, -1.74), (2.0, -1.64), (1.985, -1.63)], "brass", n=64, tone=0.5)
    m.lathe([(1.15, -2.22), (1.15, -1.40)], "dark", n=48, tone=0.5, flip=True)
    for k in range(12):
        with m.at(azimuth(30 * k + 15)):
            m.box((0.14, 0.20, 0.16), "metal", (1.87, -2.02, 0), 0.015)
            m.box((0.05, 0.10, 0.09), "brass", (1.95, -2.05, 0), 0.008)
    for k in range(3):
        with m.at(azimuth(120 * k)):
            m.sweep([(1.66, -2.2, 0), (1.62, -2.45, 0), (1.50, -2.66, 0)], [(-0.16, -0.02), (0.16, -0.02), (0.16, 0.02), (-0.16, 0.02), (-0.16, -0.02)], "metal", (1, 0, 0))
    for k in range(4):
        with m.at(azimuth(90 * k + 45), move(2.28, -1.42, 0)):
            m.cylinder((0, 0.10, 0), (0, -0.09, 0), 0.085, "metal", 20, bevel=0.01)
            m.lathe([(0.001, -0.093), (0.066, -0.093)], "lens", n=20, tone=0.5)
    # Rollers that guide the ribbon.
    for x in (-1, 1):
        for y in (-1.75, -2.1):
            m.cylinder((x * 0.112, y, -0.56), (x * 0.112, y, 0.56), 0.11, "tread", 20, bevel=0.01)
            m.box((0.16, 0.16, 0.05), "metal", (x * 0.16, y, 0.61), 0.01)
            m.box((0.16, 0.16, 0.05), "metal", (x * 0.16, y, -0.61), 0.01)
    # Marker lamps on the eave.
    for k in range(4):
        with m.at(azimuth(90 * k + HALF)):
            m.box((0.05, 0.07, 0.16), "metal", (6.955, 2.98, 0), 0.012)
            m.ball((6.985, 2.98, 0), 0.028, "beacon", 12, tone=0.05 if k in (0, 3) else 0.95)
    # Aerials.
    for a, h in ((56.25 + 22.5, 1.1), (56.25 + 27, 0.7)):
        p, n = DOME(a, 3.6)
        m.cylinder(p, p + n * 0.08, 0.03, "metal", 10, bevel=0.005)
        m.cylinder(p + n * 0.05, p + n * 0.05 + (0, h, 0), 0.007, "white", 6, r1=0.004)
    return m


WHEELS = [9.55 + 1.14 * i for i in range(5)]


def traction():
    m = Mesh(14)
    for s in (1, -1):
        with m.at(np.diag([1.0, 1, s, 1])):
            z = 0.80
            # A ladder of box sections beside the drums.
            for x in (-1.12, 1.12):
                m.box((0.12, 6.65, 0.20), "ceramic", (x, 11.75, z), 0.018, 1)
                m.box((0.03, 6.4, 0.012), "brass", (x, 11.75, z + 0.106), 0.002, 1)
            for y in np.r_[8.98 + np.arange(6) * 1.14]:
                m.box((2.14, 0.09, 0.14), "metal", (0, y, z), 0.012, 0)
            for y in WHEELS:
                for x in (-1, 1):
                    c = 0.4615 * x
                    # Motor with cooling fins, cap and carrier.
                    m.cylinder((c, y, 0.56), (c, y, 0.74), 0.11, "metal", 16)
                    m.cylinder((c, y, 0.72), (c, y, 1.36), 0.27, "metal", 20, bevel=0.02, tone=0.7)
                    for k in range(7):
                        m.cylinder((c, y, 0.92 + k * 0.055), (c, y, 0.945 + k * 0.055), 0.315, "metal", 20, bevel=0.005, tone=0.4)
                    m.cylinder((c, y, 1.34), (c, y, 1.40), 0.20, "brass", 24, bevel=0.012, tone=0.5)
                    m.cylinder((c, y, 1.39), (c, y, 1.43), 0.08, "metal", 12, bevel=0.008)
                    m.box((0.42, 0.30, 0.10), "ceramic", (x * 0.86, y, 0.80), 0.02, 0)
                    m.cylinder((x * 1.10, y, 0.80), (x * 0.95, y, 0.80), 0.05, "brass", 12)
                    m.tube([(c, y + 0.24, 1.0), (c + x * 0.18, y + 0.40, 1.02), (x * 1.0, y + 0.45, 0.94), (x * 1.09, y + 0.30, 0.91)], 0.016, "gasket", 6)
                # The spring that presses a pair together.
                m.cylinder((-0.62, y - 0.42, z), (0.62, y - 0.42, z), 0.028, "brass", 10)
                m.cylinder((-0.25, y - 0.42, z), (0.25, y - 0.42, z), 0.055, "metal", 14, bevel=0.008)
            # Shields against the sun, with a gap in the middle that shows the motors.
            shield = Shell([(1.98, 9.0), (2.06, 9.4), (2.10, 11.0), (2.10, 12.6), (2.04, 14.3), (1.94, 14.7)])
            for k in range(5):
                h = shield.length / 5
                for a0, a1 in ((50, 78), (102, 130)):
                    m.tile(shield.swapped, k * h + 0.006, (k + 1) * h - 0.006, a0 + 0.2, a1 - 0.2, "ceramic", 0.03, 0.008, 3, 6, back=True)
            for a in (50.5, 78, 102, 129.5):
                m.tube([shield(a, t)[0] - shield(a, t)[1] * 0.03 for t in np.linspace(0, shield.length, 8)], 0.02, "metal", 6)
            for y in (9.4, 11.7, 14.2):
                for a in (52, 128):
                    p = polar(2.04, a, y)
                    m.cylinder((np.sign(p[0]) * 1.12, y, z), p, 0.022, "metal", 8)
    for x in (-1.12, 1.12):
        for i in range(6):
            y = 8.98 + i * 1.14
            m.box((0.10, 0.09, 1.5), "metal", (x, y, 0), 0.012, 2)
        for i in range(5):
            y = 8.98 + i * 1.14
            d = 1 if i % 2 else -1
            m.cylinder((x, y + 0.05, -0.7 * d), (x, y + 1.09, 0.7 * d), 0.022, "metal", 8)
    # Plates at both ends, and a crown with rollers and a light.
    m.ring(0.62, 1.95, 8.50, 8.62, "metal", 0, 360, 48, 0.02, 0.4)
    m.ring(0.68, 1.62, 15.05, 15.17, "ceramic", 0, 360, 48, 0.03, 0.4)
    m.ring(1.60, 1.66, 15.07, 15.15, "brass", 0, 360, 48, 0.01, 0.4)
    for x in (-1, 1):
        for y in (15.42, 15.78):
            m.cylinder((x * 0.112, y, -0.56), (x * 0.112, y, 0.56), 0.11, "tread", 20, bevel=0.01)
        for z in (-0.62, 0.62):
            m.box((0.44, 0.82, 0.05), "metal", (0, 15.56, z), 0.012, 1) if x > 0 else None
        m.cylinder((x * 0.95, 15.1, 0.95 * x), (x * 0.95, 16.9, 0.95 * x), 0.012, "white", 8, r1=0.006)
        m.ball((x * 0.95, 16.92, 0.95 * x), 0.03, "beacon", 12, tone=0.5)
    # Tanks at the foot, wrapped in foil.
    for x in (-1.45, 1.45):
        for z in (-0.62, 0.62):
            m.ball((x, 8.98, z), 0.33, "foil", 24)
    return m


def drum():
    """Turns about z through its centre."""
    m = Mesh(15)
    t = [
        (0.05, -0.55),
        (0.30, -0.55),
        (0.32, -0.545),
        (0.32, -0.52),
        (0.38, -0.51),
        (0.43, -0.515),
        (0.45, -0.52),
        (0.461, -0.505),
        (0.461, 0.505),
        (0.45, 0.52),
        (0.43, 0.515),
        (0.38, 0.51),
        (0.32, 0.52),
        (0.32, 0.545),
        (0.30, 0.55),
        (0.05, 0.55),
    ]
    with m.at(turn("x", 90)):
        m.lathe(t[3:6], "metal", n=40, tone=0.5)
        m.lathe(t[5:11], "tread", n=40, tone=0.5)
        m.lathe(t[10:13], "metal", n=40, tone=0.5)
        for s in (-1, 1):
            for k in range(8):
                with m.at(azimuth(45 * k)):
                    m.box((0.22, 0.02, 0.06), "metal", (0.21, s * 0.525, 0), 0.006)
            m.cylinder((0, s * 0.45, 0), (0, s * 0.56, 0), 0.12, "brass", 20, bevel=0.01)
            m.lathe([(0.32, s * 0.50), (0.08, s * 0.50)], "dark", n=24, tone=0.5, flip=s < 0)
    return m


def freight():
    """A column of containers around the shaft, for a climber without passengers."""
    m = Mesh(16)
    colours = ("ceramic", "white", "oat", "indigo", "metal", "ceramic")
    m.lathe([(0.95, -5.9), (0.95, 7.9)], "foil", n=24, tone=0.5)
    for y in (-6.0, -1.55, 2.9, 7.35):
        m.ring(0.9, 3.55, y - 0.09, y + 0.09, "metal", 0, 360, 48, 0.02, 0.4)
    for level in range(3):
        for k in range(6):
            with m.at(azimuth(60 * k + 30), move(2.35, -3.775 + 4.45 * level, 0)):
                mat = colours[int(m.random.integers(6))]
                m.box((2.0, 3.9, 2.1), mat, (0, 0, 0), 0.05, 1)
                for y in np.linspace(-1.75, 1.75, 11):
                    m.box((0.04, 0.10, 1.9), mat, (1.01, y, 0), 0.015, 2)
                for z in (-1.02, 1.02):
                    for y in (-1.92, 1.92):
                        m.box((2.06, 0.14, 0.12), "metal", (0, y, z), 0.02, 0)
                    m.box((0.12, 3.9, 0.12), "metal", (0.98, 0, z), 0.02, 1)
    for k in range(6):
        with m.at(azimuth(60 * k)):
            m.cylinder((3.3, -6.0, 0), (3.3, 7.4, 0), 0.06, "metal", 10)
            m.box((0.08, 0.10, 0.10), "metal", (3.45, 7.4, 0), 0.01)
            m.ball((3.5, 7.4, 0), 0.035, "beacon", 12, tone=0.5)
    m.lathe([(1.0, -6.6), (2.2, -6.55), (2.5, -6.4), (2.6, -6.1)], "dark", n=48, tone=0.5)
    return m


def build():
    eighths = [azimuth(k * 45 + HALF) for k in range(8)]
    wheels = [move(x * 0.4615, y, 0) for y in WHEELS for x in (-1, 1)]
    return [
        Part("shell", shell_sector(), SECTORS, 0.45),
        *lounge(),
        Part("fins", fins_sector(), SECTORS, 0.5),
        Part("hinges", hinge(), eighths, 0.5),
        Part("handrails", handrail(), SECTORS[1::4], 0.5),
        Part("dock", dock(), longest=0.5),
        Part("traction", traction(), longest=0.6, layer="traction"),
        Part("drums", drum(), wheels, 0.6, layer="traction", motion="drum", sample=4),
        Part("freight", freight(), longest=1.0, layer="freight", baked=False, scene=False, distant=True),
    ]


VIEWS = {
    "out": dict(eye=(21, 3.5, 13), to=(0, 5.6, 0), fov=48),
    "near": dict(eye=(12.5, 1.0, 5.5), to=(0, 3.0, 0), fov=50),
    "below": dict(eye=(9, -8, 7), to=(0, 3.0, 0), fov=50),
    "in": dict(eye=(4.3, 1.5, 0), to=(9, 0.9, 0), fov=58),
    "ring": dict(eye=(4.3, 1.5, 0), to=(1.5, 0.9, -5), fov=65),
    "back": dict(eye=(4.6, 1.5, 0.6), to=(0.0, 1.2, 0.8), fov=65),
    "down": dict(eye=(4.3, 1.5, 0), to=(5.2, 0.0, 0.3), fov=65),
    "traction": dict(eye=(7, 11, 5), to=(0, 11.6, 0), fov=50),
    "pendulum": dict(eye=(4.5, 1.5, 0.3), to=(5.5, 1.45, 0.83), fov=45),
}
if __name__ == "__main__":
    studio.main("climber", build, VIEWS)
