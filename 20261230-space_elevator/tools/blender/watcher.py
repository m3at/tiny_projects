"""The child at the glass in the first night. It is only ever seen as a dark shape against the Earth, so that its outline
is what counts: a body of rounded forms that flow into each other, meshed from a field of distances.

It has crawled under the rail and leans on the pane. x points outwards, z to its right, y up; the origin is on the floor,
0.15 m inside of the foot of the glass."""

import numpy as np
import openvdb
from cabin import glass
from kit import Mesh, unit

AT = 5.20  # How far the origin is from the ribbon.
NECK = np.array([0.466, 0.572, 0.0])  # Where the head turns.


class Clay:
    """A field of distances on a grid, to which forms are added."""

    def __init__(self, low, high, step):
        self.low, self.step = np.asarray(low, float), step
        axes = [np.arange(a, b, step) for a, b in zip(low, high)]
        self.p = np.stack(np.meshgrid(*axes, indexing="ij"), -1).astype(np.float32)
        self.d = np.full(self.p.shape[:3], 1.0, np.float32)

    def add(self, d, soft=0.0):
        """Joins a form; `soft` is over how many metres the two flow into each other."""
        if soft:
            h = np.clip(0.5 + 0.5 * (self.d - d) / soft, 0, 1)
            self.d = self.d * (1 - h) + d * h - soft * h * (1 - h)
        else:
            self.d = np.minimum(self.d, d)

    def limb(self, a, b, ra, rb, soft=0.0, squash=(1, 1, 1)):
        """A bar with round ends that gets thinner."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        s = np.asarray(squash, float)
        q, ab = (self.p - a) / s, (b - a) / s
        t = np.clip(q @ ab / (ab @ ab), 0, 1)
        self.add((np.linalg.norm(q - t[..., None] * ab, axis=-1) - (ra + (rb - ra) * t)) * s.min(), soft)

    def crumple(self, deep, seed):
        """Creases of loose cloth: sharp ridges between soft hollows, in no direction in particular."""
        g = np.random.default_rng(seed)
        total = np.zeros_like(self.d)
        for size, share in ((0.16, 0.5), (0.085, 0.35), (0.05, 0.15)):
            warp = [np.sin(self.p @ (unit(g.normal(size=3)) * 2 * np.pi / size * 0.6) + g.uniform(0, 6)) for _ in range(2)]
            wave = np.sin(self.p @ (unit(g.normal(size=3)) * 2 * np.pi / size) + 1.3 * warp[0] + g.uniform(0, 6)) * (0.7 + 0.3 * warp[1])
            total += share * (1 - 2 * np.abs(wave))
        self.d -= deep * total

    def ball(self, at, radii, soft=0.0, turned=None):
        q = self.p - np.asarray(at, float)
        if turned is not None:
            q = q @ turned
        r = np.asarray(radii, float) * np.ones(3)
        k0, k1 = np.linalg.norm(q / r, axis=-1), np.linalg.norm(q / r**2, axis=-1)
        self.add(k0 * (k0 - 1) / np.maximum(k1, 1e-6), soft)

    def surface(self, adaptivity=0.0):
        grid = openvdb.FloatGrid()
        grid.copyFromArray(self.d)
        v, t, q = grid.convertToPolygons(isovalue=0.0, adaptivity=adaptivity)
        faces = np.concatenate([t, q[:, [0, 1, 2]], q[:, [0, 2, 3]]]).astype(int)
        v = v * self.step + self.low
        # Outside is where the field grows.
        n = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
        k = np.clip(((v[faces].mean(1) - self.low) / self.step).round().astype(int), 1, np.array(self.d.shape) - 2)
        slope = np.stack([self.d[tuple((k + e).T)] - self.d[tuple((k - e).T)] for e in np.eye(3, dtype=int)], 1)
        return v, faces if (n * slope).sum() > 0 else faces[:, ::-1]


def pane(y, z=0.0):
    """How far out the glass is at a height."""
    return np.sqrt(glass(y) ** 2 - z**2) - AT


def frame_of(forward, lean):
    """Axes forward, up and right for something that looks in a direction, `lean` degrees over to its left."""
    f = unit(np.array(forward, float))
    r = unit(np.cross(f, (0, 1, 0)))
    u = np.cross(r, f)
    a = np.radians(lean)
    return np.stack([f, u * np.cos(a) - r * np.sin(a), r * np.cos(a) + u * np.sin(a)], 1)


def body():
    m = Mesh(85)
    c = Clay((-0.40, -0.02, -0.32), (0.62, 0.76, 0.32), 0.0065)
    hips, waist, chest, neck = np.array([0.175, 0.285, 0]), np.array([0.255, 0.375, 0]), np.array([0.350, 0.475, 0]), np.array([0.432, 0.550, 0])
    # Kneeling, one knee a little ahead.
    for s, ahead in ((1, 0.0), (-1, 0.03)):
        knee = np.array([0.115 + ahead, 0.062, s * 0.085])
        c.limb(hips + [0, -0.02, s * 0.050], knee, 0.086, 0.060, 0.03)
        c.limb(knee, (-0.125 + ahead, 0.050, s * 0.075), 0.056, 0.041, 0.02)
    c.limb(hips, waist, 0.102, 0.094, 0.04, (1, 1, 1.18))
    c.limb(waist, chest, 0.094, 0.082, 0.04, (1, 1, 1.18))
    c.limb(chest, neck, 0.080, 0.050, 0.05, (1, 1, 1.45))
    # The jacket hangs loosely over the hips.
    c.limb(waist, hips - unit(waist - hips) * 0.045, 0.095, 0.104, 0.03, (1, 1, 1.14))
    # The hem of the jacket stands off, and the collar.
    axis = unit(waist - hips)
    for at, r, thick, up, wide in (
        (hips - axis * 0.055, 0.110, 0.006, unit(axis + [0.15, 0.3, 0]), 1.14),
        (neck + unit(NECK - neck) * 0.012, 0.045, 0.0105, unit(NECK - neck + [-0.03, 0.02, 0]), 1.10),
    ):
        q = c.p - at
        h = q @ up
        flat = (q - h[..., None] * up) / [1, 1, wide]
        c.add(np.hypot(np.linalg.norm(flat, axis=-1) - r, h * 0.45) - thick, 0.016)
    # The right arm goes to the glass, the left hand holds on to its foot.
    shoulder, elbow = np.array([0.395, 0.505, 0.105]), np.array([0.500, 0.415, 0.215])
    hand_y, hand_z = 0.640, 0.175
    out = unit(np.array([1.0, -(pane(hand_y + 0.01) - pane(hand_y - 0.01)) / 0.02, 0]))
    palm = np.array([pane(hand_y, hand_z), hand_y, hand_z]) - out * 0.016
    up = unit(np.array([-out[1], out[0], 0]))
    away = np.array([0, 0, -1.0])
    fingers = unit(up * 0.95 + away * 0.30)
    beside = np.cross(out, fingers)
    wrist = palm - fingers * 0.040 - out * 0.010
    cuff = elbow + (wrist - elbow) * 0.78
    left = shoulder * [1, 1, -1]
    for start, bend, end in ((shoulder, elbow, cuff), (left, (0.44, 0.34, -0.19), (0.37, 0.18, -0.19))):
        c.limb(start, bend, 0.045, 0.041, 0.05)
        c.limb(bend, end, 0.040, 0.030, 0.02)
        # Wide at its end, where it falls back.
        c.limb(np.asarray(end) + (np.asarray(bend) - end) * 0.12, end, 0.029, 0.034, 0.01)
    c.crumple(0.0105, 3)
    for s, ahead in ((1, 0.0), (-1, 0.03)):
        c.limb((-0.12 + ahead, 0.040, s * 0.075), (-0.235 + ahead, 0.020, s * 0.070), 0.026, 0.017, 0.008)
        c.ball((-0.150 + ahead, 0.036, s * 0.074), (0.034, 0.026, 0.026), 0.02)
    # The neck.
    c.limb(neck + [-0.01, 0.0, 0], NECK + [0.03, 0.035, -0.008], 0.031, 0.029, 0.010)
    m.add(*c.surface(0.25), "night", tone=0.5)
    # The hand by itself, as it is finer.
    h = Clay(np.minimum(cuff, palm) - 0.085, np.maximum(cuff, palm) + 0.10, 0.0022)
    h.limb(elbow + (wrist - elbow) * 0.70, wrist, 0.0190, 0.0155, 0.0)
    h.ball(palm - fingers * 0.004, (0.0105, 0.031, 0.0270), 0.018, np.stack([out, fingers, beside], 1))
    for angle, root, long, r in ((-27, -0.021, 0.041, 0.0050), (-9, -0.008, 0.049, 0.0056), (7, 0.007, 0.052, 0.0058), (24, 0.020, 0.046, 0.0056)):
        a = np.radians(angle)
        way = fingers * np.cos(a) + beside * np.sin(a)
        start = palm + fingers * 0.022 + beside * root
        middle = start + way * long * 0.5 - out * 0.005
        h.limb(start, middle, r * 1.08, r, 0.006)
        h.limb(middle, start + way * long + out * 0.004, r, r * 0.82, 0.003)
    thumb = unit(fingers * 0.45 + beside)
    h.limb(palm - fingers * 0.018 + beside * 0.018, palm - fingers * 0.004 + beside * 0.046, 0.0085, 0.0065, 0.008)
    h.limb(palm - fingers * 0.004 + beside * 0.046, palm - fingers * 0.004 + beside * 0.046 + thumb * 0.022 + out * 0.004, 0.0065, 0.0052, 0.004)
    m.add(*h.surface(0.05), "night", tone=0.9)
    return m


def head():
    """Around `NECK`. It looks along x, and leans over to its left."""
    m = Mesh(86)
    c = Clay((-0.17, -0.10, -0.15), (0.24, 0.30, 0.13), 0.0036)
    axes = frame_of((1, -0.34, 0), 20)
    centre = np.array([0.072, 0.112, -0.028])
    to = lambda *p: centre + axes @ np.array(p, float)
    c.limb((-0.02, -0.03, 0), to(-0.03, -0.055, 0), 0.031, 0.032)
    c.ball(to(-0.010, 0.026, 0), (0.099, 0.090, 0.079), 0.012, axes)
    c.ball(to(0.028, -0.030, 0), (0.062, 0.068, 0.058), 0.03, axes)
    # Cheeks, chin, lips, nose.
    c.ball(to(0.044, -0.048, 0), (0.040, 0.032, 0.050), 0.02, axes)
    c.ball(to(0.064, -0.080, 0), 0.0155, 0.016)
    c.ball(to(0.0850, -0.0555, 0), (0.0075, 0.0052, 0.015), 0.006, axes)
    c.ball(to(0.0830, -0.0650, 0), (0.0075, 0.0052, 0.013), 0.005, axes)
    c.limb(to(0.082, -0.012, 0), to(0.0955, -0.033, 0), 0.0058, 0.0092, 0.011)
    c.ball(to(0.070, 0.030, 0), (0.020, 0.030, 0.046), 0.03, axes)
    for s in (1, -1):
        c.ball(to(-0.008, -0.018, s * 0.080), (0.018, 0.027, 0.0085), 0.006, axes)
    m.add(*c.surface(0.06), "night", tone=0.9)
    # Hair: combed back into a knot that has come loose.
    h = Clay((-0.20, -0.10, -0.16), (0.24, 0.32, 0.14), 0.0036)
    q = (h.p - centre) @ axes
    around = np.arctan2(q[..., 2], q[..., 1])
    comb = 0.0028 * np.sin(around * 21 + 14 * q[..., 0]) + 0.002 * np.sin(around * 9 - 30 * q[..., 0])
    shell = np.linalg.norm((q - [-0.016, 0.032, 0]) / [1.10, 1.01, 0.92], axis=-1) - 0.0945 - comb
    # It begins above the forehead and behind the ears.
    edge = q[..., 0] * 0.80 - q[..., 1] * 0.62 - 0.014 + 0.006 * np.sin(q[..., 2] * 60)
    low = -q[..., 1] - 0.062 + 0.30 * np.maximum(q[..., 0] + 0.03, 0)
    h.add(np.maximum(np.maximum(shell, edge), low))
    knot = (q - [-0.102, 0.098, 0.004]) / [1.0, 0.92, 1.05]
    swirl = np.arctan2(knot[..., 1], knot[..., 0]) * 3 + knot[..., 2] * 90
    h.add(np.linalg.norm(knot, axis=-1) - 0.033 - 0.0045 * np.sin(swirl), 0.006)
    m.add(*h.surface(0.05), "night", tone=0.05)
    # Loose strands: from the knot, over the nape, before the ear, and a few across the forehead.
    r = m.random

    def strand(root, way, long, curl, thick=0.0014):
        s = np.linspace(0, 1, 8)[:, None]
        root, way = np.array(root, float), unit(np.array(way, float))
        bend = unit(r.normal(size=3))
        path = root + way * long * s + bend * curl * s**2 + np.array([0, -1, 0]) * long * 0.35 * s**2
        points = centre + path @ axes.T
        for i in range(7):
            m.cylinder(points[i], points[i + 1], thick * (1 - 0.10 * i), "night", 4, r1=thick * (0.9 - 0.10 * i), caps=False, tone=0.05)

    for _ in range(16):
        d = unit(r.normal(size=3) + [-0.7, 0.6, 0])
        strand(np.array([-0.102, 0.098, 0.004]) + d * 0.030, d + [-0.2, 0.3, 0], r.uniform(0.018, 0.055), 0.022)
    for _ in range(14):
        z = r.uniform(-0.05, 0.05)
        strand((-0.088 + 0.4 * abs(z), -0.045, z), (-0.5, -0.9, r.normal() * 0.4), r.uniform(0.02, 0.055), 0.016)
    for s in (1, 1, 1, -1, -1):
        strand((0.022, 0.012 + r.uniform(-0.01, 0.01), s * 0.079), (-0.05, -1, s * 0.15), r.uniform(0.04, 0.065), 0.016, 0.0022)
    for _ in range(9):
        z = r.uniform(-0.045, 0.045)
        strand((0.060, 0.086 - abs(z) * 0.3, z), (0.8, 0.35, r.normal() * 0.6), r.uniform(0.02, 0.045), 0.018)
    for _ in range(12):
        a = r.uniform(-1.2, 1.2)
        strand((r.uniform(-0.07, 0.03), 0.124 * np.cos(a), 0.088 * np.sin(a)), (-0.7, 0.5 * np.cos(a), 0.5 * np.sin(a)), r.uniform(0.02, 0.05), 0.010)
    return m
