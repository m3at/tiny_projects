"""A few people, seen from some way off, mostly from behind. They face +x and stand on y = 0."""

import numpy as np
from kit import Mesh, move, turn, unit


def body(m, sections, mat, tone, folds=0.0, n=20):
    """A skin through ellipses (y, half depth, half width, forward), with folds that get deeper downwards."""
    t = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    top, low = sections[-1][0], sections[0][0]
    loops = []
    for y, d, w, x in sections:
        deep = folds * ((top - y) / (top - low)) ** 1.5
        r = 1 + deep * (np.sin(7 * t + 1.0) + 0.6 * np.sin(11 * t + y * 3))
        loops.append(np.stack([x + d * r * np.cos(t), np.full(n, y), w * r * np.sin(t)], 1))
    m.loft(loops, mat, tone)


def limb(m, points, radii, mat, tone, n=10):
    p = np.asarray(points, float)
    s = np.linspace(0, len(p) - 1, 9)
    line = np.stack([np.interp(s, range(len(p)), p[:, k]) for k in range(3)], 1)
    line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
    r = np.interp(s, range(len(p)), radii)
    axis = unit(np.gradient(line, axis=0))
    side = unit(np.cross(axis, (0.3, 0.1, 1.0)))
    other = np.cross(axis, side)
    t = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    m.loft([c + q * (np.cos(t)[:, None] * a + np.sin(t)[:, None] * b) for c, q, a, b in zip(line, r, side, other)], mat, tone)


def head(m, y, x, look, hair, tone, bun=False, long=False):
    """`look` is how far up it looks, in degrees."""
    limb(m, [(x - 0.005, y - 0.13, 0), (x + 0.004, y - 0.05, 0), (x + 0.012, y + 0.02, 0)], [0.056, 0.050, 0.050], "skin", tone)
    with m.at(move(x + 0.012, y + 0.02, 0), turn("z", look), move(0.012, 0.095, 0)):
        t = np.linspace(-np.pi / 2, np.pi / 2, 11)
        # Skull, jaw, nose; then hair as a cap that is larger and set back.
        body(m, [(0.112 * np.sin(a), 0.092 * np.cos(a) + 1e-3, (0.074 - 0.012 * (np.sin(a) < 0)) * np.cos(a) + 1e-3, 0.004 - 0.010 * np.sin(a)) for a in t], "skin", tone, n=14)
        m.ball((0.092, -0.018, 0), 0.016, "skin", 8, tone=tone)
        for s in (1, -1) if not long else ():
            m.ball((-0.004, -0.012, s * 0.074), 0.018, "skin", 8, tone=tone)
        cap = [(0.124 * np.sin(a) + 0.012, 0.099 * np.cos(a) + 1e-3, 0.084 * np.cos(a) + 1e-3, -0.017) for a in np.linspace(-0.55, np.pi / 2, 9)]
        body(m, cap, hair, 0.4, n=14)
        if bun:
            m.ball((-0.105, 0.045, 0), 0.047, hair, 12, tone=0.4)
        if long:
            body(m, [(-0.24, 0.018, 0.070, -0.070), (-0.12, 0.034, 0.080, -0.066), (0.0, 0.05, 0.080, -0.060), (0.05, 0.05, 0.07, -0.05)], hair, 0.4, 0.05, 14)


def legs(m, mat, tone, top=0.86, gap=0.085, stride=0.0, shoe="gasket"):
    for s in (1, -1):
        x = s * stride
        limb(m, [(0, top, s * gap * 0.9), (x * 0.45 + 0.012, top * 0.54, s * gap), (x - 0.01, 0.07, s * gap)], [0.088, 0.060, 0.047], mat, tone)
        with m.at(move(x + 0.035, 0.0, s * (gap + 0.004)), turn("y", -8 * s)):
            body(m, [(0.0, 0.128, 0.042, 0), (0.035, 0.125, 0.045, 0), (0.07, 0.085, 0.040, -0.03), (0.10, 0.052, 0.036, -0.05)], shoe, 0.4, n=14)


def woman(seed=81, coat="indigo", hair="gasket", look=24):
    """In a long coat, hands in its pockets."""
    m = Mesh(seed)
    legs(m, "smoked", 0.3, 0.6, 0.07)
    body(
        m,
        [
            (0.36, 0.150, 0.190, -0.01),
            (0.55, 0.142, 0.186, -0.008),
            (0.80, 0.130, 0.178, 0),
            (1.00, 0.108, 0.150, 0.004),
            (1.16, 0.112, 0.158, 0.006),
            (1.29, 0.106, 0.178, 0),
            (1.355, 0.085, 0.165, -0.006),
            (1.395, 0.062, 0.100, -0.010),
            (1.43, 0.055, 0.066, -0.006),
        ],
        coat,
        0.5,
        0.035,
    )
    for s in (1, -1):
        m.ball((-0.006, 1.318, s * 0.158), 0.063, coat, 12, tone=0.55)
        limb(m, [(-0.005, 1.335, s * 0.165), (-0.045, 1.08, s * 0.225), (0.045, 0.88, s * 0.175)], [0.056, 0.047, 0.044], coat, 0.55)
    body(m, [(1.395, 0.080, 0.088, 0), (1.425, 0.088, 0.096, 0.004), (1.465, 0.078, 0.084, 0.006), (1.48, 0.062, 0.066, 0.006)], "oat", 0.7, 0.02)
    head(m, 1.47, 0.0, look, hair, 0.4, bun=True)
    return m


def man(seed=82, coat="smoked", hair="gasket", look=20, stride=0.0, lamp=False):
    """In a jacket, arms at ease; or walking, perhaps with a lantern."""
    m = Mesh(seed)
    legs(m, "indigo" if coat == "smoked" else "smoked", 0.2, 0.90, 0.092, stride)
    body(
        m,
        [
            (0.76, 0.128, 0.180, 0),
            (0.90, 0.130, 0.182, 0),
            (1.06, 0.118, 0.172, 0.004),
            (1.24, 0.125, 0.196, 0.006),
            (1.38, 0.116, 0.212, 0),
            (1.45, 0.092, 0.190, -0.008),
            (1.495, 0.066, 0.110, -0.012),
            (1.53, 0.058, 0.068, -0.006),
        ],
        coat,
        0.6,
        0.022,
    )
    for s in (1, -1):
        swing = -s * stride * 0.7
        m.ball((-0.006, 1.412, s * 0.186), 0.070, coat, 12, tone=0.6)
        limb(m, [(-0.005, 1.43, s * 0.195), (-0.03 + swing * 0.4, 1.15, s * 0.245), (0.03 + swing, 0.90, s * 0.225)], [0.062, 0.050, 0.040], coat, 0.6)
        m.ball((0.035 + swing * 1.08, 0.855, s * 0.225), 0.044, "skin", 10, squash=1.25, tone=0.45)
    if lamp:
        with m.at(move(0.05, 0.42, 0.24)):
            m.tube([(0, 0.40, 0), (0, 0.24, 0)], 0.004, "gasket", 4)
            m.lathe([(0.05, 0), (0.085, 0.05), (0.092, 0.12), (0.085, 0.19), (0.05, 0.24)], "paper", n=16, tone=0.5)
            m.cylinder((0, 0.235, 0), (0, 0.25, 0), 0.052, "smoked", 12)
            m.cylinder((0, -0.012, 0), (0, 0.003, 0), 0.052, "smoked", 12)
    head(m, 1.57, 0.0, look, hair, 0.45)
    return m


def child(seed=83, look=30):
    """Reaching up for a hand on its right."""
    m = Mesh(seed)
    legs(m, "smoked", 0.5, 0.52, 0.062)
    body(m, [(0.42, 0.118, 0.140, 0), (0.55, 0.108, 0.132, 0), (0.70, 0.092, 0.118, 0), (0.80, 0.088, 0.128, 0), (0.855, 0.068, 0.110, 0), (0.89, 0.05, 0.055, 0)], "oat", 0.8, 0.03)
    limb(m, [(0, 0.84, -0.115), (-0.02, 0.70, -0.165), (0.02, 0.57, -0.150)], [0.042, 0.036, 0.030], "oat", 0.8)
    limb(m, [(0, 0.84, 0.115), (0.02, 0.86, 0.20), (0.03, 0.90, 0.285)], [0.042, 0.035, 0.028], "oat", 0.8)
    with m.at(move(0, 0.92, 0)), m.at(np.diag([0.88, 0.88, 0.88, 1.0])):
        head(m, 0.0, 0.0, look, "smoked", 0.4, long=True)
    return m


def sitter(seed=84, look=18):
    """On a step 0.5 m high whose edge is at x = 0."""
    m = Mesh(seed)
    for s in (1, -1):
        limb(m, [(-0.30, 0.60, s * 0.09), (0.08, 0.60, s * 0.11), (0.12, 0.54, s * 0.11), (0.15, 0.08, s * 0.10)], [0.092, 0.075, 0.066, 0.045], "smoked", 0.4)
        with m.at(move(0.19, 0.0, s * 0.10)):
            body(m, [(0.0, 0.128, 0.042, 0), (0.035, 0.125, 0.045, 0), (0.07, 0.085, 0.040, -0.03), (0.10, 0.052, 0.036, -0.05)], "gasket", 0.4, n=14)
        m.ball((-0.302, 1.085, s * 0.178), 0.064, "white", 12, tone=0.5)
        limb(m, [(-0.30, 1.10, s * 0.185), (-0.20, 0.84, s * 0.24), (0.02, 0.70, s * 0.10)], [0.058, 0.048, 0.038], "white", 0.5)
    body(
        m,
        [
            (0.50, 0.150, 0.185, -0.30),
            (0.64, 0.130, 0.176, -0.31),
            (0.85, 0.112, 0.162, -0.33),
            (1.02, 0.112, 0.180, -0.32),
            (1.12, 0.090, 0.180, -0.31),
            (1.18, 0.062, 0.100, -0.30),
            (1.215, 0.055, 0.064, -0.295),
        ],
        "white",
        0.5,
        0.02,
    )
    with m.at(move(-0.29, 0, 0)):
        head(m, 1.255, 0.0, look, "gasket", 0.5, long=True)
    return m
