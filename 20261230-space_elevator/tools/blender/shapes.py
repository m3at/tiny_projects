"""Lines and shells that several things are made of."""

import numpy as np
from kit import Detail, unit


def along(points, n):
    """Resamples a line of points evenly, after rounding it off with a spline."""
    p = np.asarray(points, float)
    t = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    m = np.gradient(p, t, axis=0)
    fine = np.linspace(0, t[-1], 400)
    i = np.clip(np.searchsorted(t, fine, side="right") - 1, 0, len(t) - 2)
    h = (t[i + 1] - t[i])[:, None]
    s = ((fine - t[i]) / h[:, 0])[:, None]
    q = (2 * s**3 - 3 * s**2 + 1) * p[i] + (s**3 - 2 * s**2 + s) * h * m[i] + (3 * s**2 - 2 * s**3) * p[i + 1] + (s**3 - s**2) * h * m[i + 1]
    length = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]
    even = np.linspace(0, length[-1], n + 1)
    return np.stack([np.interp(even, length, q[:, k]) for k in range(q.shape[1])], 1), length[-1]


class Shell:
    """A surface of revolution, whose points are given by an azimuth in degrees and a length along its profile."""

    def __init__(self, profile):
        self.line, self.length = along(profile, 300)
        self.s = np.linspace(0, self.length, 301)
        self.tangent = unit(np.gradient(self.line, axis=0))

    def __call__(self, a, s):
        a = np.radians(a)
        r, y = (np.interp(s, self.s, self.line[:, k]) for k in (0, 1))
        tr, ty = (np.interp(s, self.s, self.tangent[:, k]) for k in (0, 1))
        c, d = np.cos(a), np.sin(a)
        return np.stack([r * c, y, r * d], -1), unit(np.stack([ty * c, -tr, ty * d], -1))

    def swapped(self, s, a):
        """With the order that makes u cross v point outwards."""
        return self(a, s)

    def radius(self, s):
        return np.interp(s, self.s, self.line[:, 0])


def clump(m, at, size, count):
    r = m.random
    for i in range(count):
        t, lean = r.uniform(0, 2 * np.pi), r.uniform(0.15, 0.9)
        d = np.array([np.cos(t), 0, np.sin(t)])
        side = np.array([-d[2], 0, d[0]]) * 0.022 * (0.6 + size)
        s = np.linspace(0, 1, 4)[:, None]
        h = size * r.uniform(0.7, 1.1)
        spine = np.asarray(at) + d * lean * h * s**2 * 0.9 + np.array([0, 1, 0]) * h * (s - 0.35 * lean * s**2)
        w = (1 - s) ** 0.6 * 1.0 + 0.03
        tone = r.uniform(0.25, 0.95)
        if Detail.fine:
            m.grid(np.stack([spine - side * w, spine + side * w], 1), "leaf", None, tone)
        elif i % 2:
            m.grid(np.stack([spine - side * w * 2, spine + side * w * 2], 1)[::3], "leaf", None, tone)


def rib(m, line, deep, wide, mat="panel"):
    t = unit(np.gradient(line, axis=0))
    out = np.stack([t[:, 1], -t[:, 0]], 1)
    shape = np.array([(0.5, 0.30), (0.42, 0.46), (0.0, 0.5), (-0.42, 0.46), (-0.5, 0.30), (-0.34, -0.46), (0, -0.5), (0.34, -0.46)])
    deep, wide = np.broadcast_to(deep, len(line)), np.broadcast_to(wide, len(line))
    m.loft([[(p[0] + o[0] * d * v, p[1] + o[1] * d * v, w * u) for u, v in shape] for p, o, d, w in zip(line, out, deep, wide)], mat, 0.5)
    return out
