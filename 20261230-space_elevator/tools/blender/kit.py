"""Primitives for building things from numpy arrays, in metres and in the site's frame (y up).

A `Mesh` collects triangles with a material, a coordinate in metres along (u) and across (v) the grain, and a random
tone per piece. Transforms nest by `with mesh.at(...)`.
"""

import math
from contextlib import contextmanager

import numpy as np

# In the order of the constants in src/things/surfaces.wgsl.
MATERIALS = [
    "ceramic",
    "dark",
    "brass",
    "timber",
    "smoked",
    "indigo",
    "oat",
    "foil",
    "metal",
    "tread",
    "radiator",
    "lamp",
    "gasket",
    "paper",
    "leaf",
    "berth",
    "white",
    "beacon",
    "glass",
    "floorglass",
    "porcelain",
    "lens",
    "water",
    "soil",
    "deck",
    "cells",
    "veil",
    "panel",
    "paving",
    "bark",
    "hall",
    "spot",
    "skin",
    "drawing",
    "crayon",
    "folded",
    "battens",
    "wire",
    "filament",
    "night",
]
# The radius in metres that a tone of 1 stands for.
WIRE_RANGE = 0.12
ID = {name: i for i, name in enumerate(MATERIALS)}


class Detail:
    """Whether to build what is seen from near, with chamfers, or a simpler twin for afar."""

    fine = True


def sides(n, least):
    return n if Detail.fine else max(n // 2, least)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def move(x=0.0, y=0.0, z=0.0):
    m = np.eye(4)
    m[:3, 3] = x, y, z
    return m


def turn(axis, degrees):
    """Right-handed rotation about an axis, 'x', 'y', 'z' or a vector."""
    a = unit({"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}.get(axis, axis) if isinstance(axis, str) else axis)
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    m = np.eye(4)
    m[:3, :3] = np.eye(3) + s * k + (1 - c) * k @ k
    return m


def scale(x, y=None, z=None):
    return np.diag([x, x if y is None else y, x if z is None else z, 1.0])


def azimuth(degrees):
    """Turns +x towards +z, as the angles of all lathes go."""
    return turn("y", -degrees)


def frame(x, y, z, at=(0, 0, 0)):
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, at
    return m


def polar(r, degrees, y=0.0):
    a = np.radians(degrees)
    return np.array([r * np.cos(a), y, r * np.sin(a)])


class Mesh:
    def __init__(self, seed=0):
        self.v, self.t, self.uv, self.mat, self.tone = [], [], [], [], []
        self.count = 0
        self.stack = [np.eye(4)]
        self.random = np.random.default_rng(seed)

    @contextmanager
    def at(self, *transforms):
        m = self.stack[-1]
        for t in transforms:
            m = m @ t
        self.stack.append(m)
        yield self
        self.stack.pop()

    def add(self, v, faces, mat, uv=None, tone=None):
        """Triangles or quads that index `v`, with corners counterclockwise as seen from outside."""
        v = np.asarray(v, float)
        faces = np.asarray(faces)
        if faces.shape[1] == 4:
            faces = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
        m = self.stack[-1]
        if np.linalg.det(m[:3, :3]) < 0:
            faces = faces[:, ::-1]
        self.v.append(v @ m[:3, :3].T + m[:3, 3])
        self.uv.append(np.zeros((len(v), 2)) if uv is None else np.asarray(uv, float))
        self.t.append(faces + self.count)
        self.mat.append(np.full(len(faces), ID[mat]))
        self.tone.append(np.full(len(faces), self.random.random() if tone is None else tone))
        self.count += len(v)

    # --- solids

    def box(self, size, mat, at=(0, 0, 0), bevel=0.004, grain=None, tone=None):
        """A box with chamfers, which shade as if they were round. `grain` is the axis that u follows."""
        s = np.asarray(size, float) / 2
        b = min(bevel, *(s * 0.49))
        grain = int(np.argmax(s)) if grain is None else grain
        v, uv, faces, where = [], [], [], {}
        shift = self.random.random(2) * 7
        for axis in range(3):
            for sign in (-1, 1):
                i, j = (axis + 1) % 3, (axis + 2) % 3
                for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    p = np.zeros(3)
                    p[axis], p[i], p[j] = sign * s[axis], a * (s[i] - b), c * (s[j] - b)
                    where[axis, sign, *(int(x) for x in np.sign(p + 1e-9))] = len(v)
                    v.append(p)
                    along = p[grain] if axis != grain else p[i]
                    across = p[j if i == grain else i] if axis != grain else p[j]
                    uv.append((along + shift[0], across + shift[1] + (axis * 3 + sign) * 0.37))
                k = len(v) - 4
                faces.append((k, k + 1, k + 2, k + 3) if sign > 0 else (k + 3, k + 2, k + 1, k))
        if not Detail.fine:
            v = np.array(v) * [s[k] / max(s[k] - b, 1e-9) for k in range(3)]
            v = np.clip(v, -s, s) + at
            self.add(v, faces, mat, uv, self.random.random() if tone is None else tone)
            return
        tris = []
        for axis in range(3):
            i, j = (axis + 1) % 3, (axis + 2) % 3
            for a in (-1, 1):
                for c in (-1, 1):

                    def corner(face, end):
                        k = [0, 0, 0]
                        k[axis], k[i], k[j] = end, a, c
                        return where[face, a if face == i else c, *k]

                    q = [corner(i, -1), corner(i, 1), corner(j, 1), corner(j, -1)]
                    faces.append(q if a * c < 0 else q[::-1])
        for a in (-1, 1):
            for c in (-1, 1):
                for d in (-1, 1):
                    q = [where[0, a, a, c, d], where[1, c, a, c, d], where[2, d, a, c, d]]
                    tris.append(q if a * c * d > 0 else q[::-1])
        v = np.array(v) + at
        tone = self.random.random() if tone is None else tone
        self.add(v, faces, mat, uv, tone)
        self.add(v, tris, mat, uv, tone)

    def grid(self, points, mat, uv=None, tone=None, flip=False):
        """A surface through points[i][j]; outside is where i cross j points to."""
        p = np.asarray(points, float)
        n, m = p.shape[:2]
        i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
        k = (i * m + j).ravel()
        f = np.stack([k, k + m, k + m + 1, k + 1], 1)
        if uv is None:
            du = np.linalg.norm(np.diff(p, axis=0), axis=-1).max(1)
            dv = np.linalg.norm(np.diff(p, axis=1), axis=-1).max(0)
            u, w = np.concatenate([[0], du.cumsum()]), np.concatenate([[0], dv.cumsum()])
            uv = np.stack(np.meshgrid(u, w, indexing="ij"), -1)
        # Split alike on both sides, so that the two faces of a curved sheet do not cut through each other.
        f = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
        self.add(p.reshape(-1, 3), f[:, ::-1] if flip else f, mat, np.asarray(uv).reshape(-1, 2), tone)

    def lathe(self, profile, mat, a0=0.0, a1=360.0, n=48, tone=None, grain="around", flip=False):
        """Turns points (r, y) about the y axis. A profile that goes up faces outwards."""
        p = np.asarray(profile, float)
        if a1 - a0 > 359 or n > 3:
            n = sides(n, 6 if a1 - a0 > 359 else 2)
        a = np.radians(np.linspace(a0, a1, n + 1))
        length = np.concatenate([[0], np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()])
        pts = np.stack([np.outer(p[:, 0], np.cos(a)), np.repeat(p[:, 1:2], n + 1, 1), np.outer(p[:, 0], np.sin(a))], -1)
        around = np.broadcast_to(a * p[:, 0].max(), pts.shape[:2])
        up = np.broadcast_to(length[:, None], pts.shape[:2])
        self.grid(pts, mat, np.stack([around, up] if grain == "around" else [up, around], -1), tone, flip)

    def ring(self, r0, r1, y0, y1, mat, a0=0.0, a1=360.0, n=48, bevel=0.004, tone=None, grain="around"):
        """An arc with a rectangular section; ends are closed if it is not a full turn."""
        b = min(bevel, abs(r1 - r0) * 0.45, abs(y1 - y0) * 0.45)
        p = [(r0 + b, y0), (r1 - b, y0), (r1, y0 + b), (r1, y1 - b), (r1 - b, y1), (r0 + b, y1), (r0, y1 - b), (r0, y0 + b)]
        if not Detail.fine:
            p = [(r0, y0), (r1, y0), (r1, y1), (r0, y1)]
        self.arc(p, mat, a0, a1, n, tone, grain)

    def arc(self, section, mat, a0=0.0, a1=360.0, n=48, tone=None, grain="around"):
        """Turns a closed, convex section of points (r, y), counterclockwise."""
        tone = self.random.random() if tone is None else tone
        self.lathe([*section, section[0]], mat, a0, a1, n, tone, grain)
        if a1 - a0 < 359.9:
            for a, order in ((a0, -1), (a1, 1)):
                v = [polar(r, a, y) for r, y in section]
                k = len(v)
                f = [(0, i, i + 1)[::order] for i in range(1, k - 1)]
                self.add(v, f, mat, np.asarray(section), tone)

    def cylinder(self, p0, p1, r, mat, n=16, r1=None, bevel=0.0, caps=True, tone=None):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        r1 = r if r1 is None else r1
        axis = p1 - p0
        length = np.linalg.norm(axis)
        y = axis / length
        x = unit(np.cross(y, (0, 0, 1) if abs(y[2]) < 0.9 else (1, 0, 0)))
        z = np.cross(x, y)
        b = min(bevel, length * 0.45, r * 0.9) if Detail.fine else 0
        profile = [(r, 0), (r1, length)]
        if caps:
            profile = [(1e-4, 0), (r - b, 0), *([(r, b)] if b else [])] + [*([(r1, length - b)] if b else []), (r1 - b, length), (1e-4, length)]
        with self.at(frame(x, y, z, p0)):
            self.lathe(profile, mat, 0, 360, n, tone, "up")

    def wire(self, path, r, n=5, mat="wire"):
        """A thin bar, or a "filament" of light, that never gets narrower than a pixel: solids.wgsl reads its radius from
        the tone, and moves its corners outwards by their normals."""
        self.tube(path, r, mat, n, tone=r / WIRE_RANGE, caps=False)

    def tube(self, path, r, mat, n=8, closed=False, tone=None, caps=True):
        """A round bar along a path."""
        a = np.linspace(0, 2 * np.pi, sides(n, 3) + 1)
        self.sweep(path, np.stack([np.cos(a), np.sin(a)], 1) * r, mat, None, closed, tone, caps)

    def sweep(self, path, section, mat, up=(0, 1, 0), closed=False, tone=None, caps=True):
        """Moves a section of points (side, up), closed by repeating its first one, along a path."""
        p = np.asarray(path, float)
        section = np.asarray(section, float)
        if closed:
            tangent = unit(np.roll(p, -1, 0) - np.roll(p, 1, 0))
            p, tangent = np.concatenate([p, p[:1]]), np.concatenate([tangent, tangent[:1]])
        else:
            tangent = unit(np.gradient(p, axis=0)) if len(p) > 2 else unit(np.repeat(p[1:] - p[:1], 2, 0))
        if up is None:
            u = np.zeros_like(p)
            first = (0, 1, 0) if abs(tangent[0][1]) < 0.9 else (1, 0, 0)
            u[0] = unit(first - tangent[0] * np.dot(first, tangent[0]))
            for i in range(1, len(p)):
                u[i] = unit(u[i - 1] - tangent[i] * np.dot(u[i - 1], tangent[i]))
        else:
            u = np.broadcast_to(np.asarray(up, float), p.shape)
            u = unit(u - tangent * np.sum(u * tangent, 1, keepdims=True))
        side = np.cross(tangent, u)
        pts = p[:, None] + side[:, None] * section[None, :, :1] + u[:, None] * section[None, :, 1:]
        tone = self.random.random() if tone is None else tone
        area = 0.5 * np.sum(section[:-1, 0] * section[1:, 1] - section[1:, 0] * section[:-1, 1])
        self.grid(pts, mat, None, tone, flip=area < 0)
        if caps and not closed:
            k = len(section) - 1
            fan = np.array([(0, i, i + 1) for i in range(1, k - 1)])[:, :: 1 if area > 0 else -1]
            self.add(pts[0][:k], fan, mat, section[:k], tone)
            self.add(pts[-1][:k], fan[:, ::-1], mat, section[:k], tone)

    def ball(self, centre, r, mat, n=16, squash=1.0, tone=None):
        a = np.linspace(-np.pi / 2, np.pi / 2, n // 2 + 1)
        with self.at(move(*centre)):
            self.lathe(np.stack([np.cos(a) * r + 1e-5, np.sin(a) * r * squash], 1), mat, 0, 360, n, tone)

    def tile(self, surface, u0, u1, v0, v1, mat, thick=0.03, bevel=0.006, nu=6, nv=4, tone=None, back=False):
        """A plate on surface(u, v) -> (point, normal), arrays in and out, in the unit of u and v, with a raised edge."""

        def at(u, v, h):
            p, n = surface(u, v)
            return p + n * h

        nu, nv = sides(nu, 1), sides(nv, 2)
        us, vs = np.linspace(u0, u1, nu + 1), np.linspace(v0, v1, nv + 1)
        p, _ = surface(np.array([u0, u1, u0]), np.array([v0, v0, v1]))
        eu, ev = bevel * (u1 - u0) / np.linalg.norm(p[1] - p[0]), bevel * (v1 - v0) / np.linalg.norm(p[2] - p[0])
        inner = np.stack(np.meshgrid(np.clip(us, u0 + eu, u1 - eu), np.clip(vs, v0 + ev, v1 - ev), indexing="ij"), -1)
        outer = np.stack(np.meshgrid(us, vs, indexing="ij"), -1)
        tone = self.random.random() if tone is None else tone
        shift = self.random.random(2) * 5
        length = np.array([np.linalg.norm(p[1] - p[0]) / (u1 - u0), np.linalg.norm(p[2] - p[0]) / (v1 - v0)])

        def edge(a):
            return np.concatenate([a[:, 0], a[-1, 1:], a[:-1, -1][::-1], a[0, 1:-1][::-1], a[:1, 0]])

        def points(uv, h):
            flat = uv.reshape(-1, 2)
            return at(flat[:, 0], flat[:, 1], h).reshape(uv.shape[:-1] + (3,))

        top = points(inner, thick)
        self.grid(top, mat, inner * length + shift, tone)
        levels = [(outer, 0), (outer, thick - bevel), (inner, thick)] if Detail.fine else [(outer, 0), (inner, thick)]
        rim = np.stack([points(edge(q), h) for q, h in levels])
        self.grid(rim, mat, np.stack([edge(outer) * length + shift] * len(levels)), tone, flip=True)
        if back:
            self.grid(points(outer, 0), mat, outer * length + shift, tone, flip=True)

    def plate(self, outline, thick, mat, bevel=0.004, tone=None):
        """A flat piece whose convex outline of (x, z) goes counterclockwise as seen from above, from y=0 up."""
        o = np.asarray(outline, float)[::-1]
        c = o.mean(0)
        inner = c + (o - c) * (1 - bevel / np.linalg.norm(o - c, axis=1, keepdims=True))
        tone = self.random.random() if tone is None else tone

        def level(q, y):
            q = np.concatenate([q, q[:1]])
            return np.stack([q[:, 0], np.full(len(q), y), q[:, 1]], 1)

        rows = np.stack([level(inner, 0), level(o, bevel), level(o, thick - bevel), level(inner, thick)])
        self.grid(rows, mat, np.stack([rows[..., 0], rows[..., 2] + rows[..., 1]], -1), tone)
        k = len(o)
        fan = np.array([(0, i, i + 1) for i in range(1, k - 1)])
        self.add(level(inner, thick)[:k], fan[:, ::-1] if _area(o) > 0 else fan, mat, inner, tone)
        self.add(level(inner, 0)[:k], fan if _area(o) > 0 else fan[:, ::-1], mat, inner, tone)

    def loft(self, loops, mat, tone=None, grain="along", caps=True):
        """A skin over closed loops of points."""
        p = np.asarray(loops, float)
        ahead = p[len(p) // 2 + 1].mean(0) - p[len(p) // 2].mean(0)
        middle = p[len(p) // 2]
        if np.dot(np.cross(middle - middle.mean(0), np.roll(middle, -1, 0) - middle.mean(0)).sum(0), ahead) > 0:
            p = p[:, ::-1]
        p = np.concatenate([p, p[:, :1]], 1)
        tone = self.random.random() if tone is None else tone
        self.grid(p, mat, None, tone)
        if caps:
            k = p.shape[1] - 1
            fan = np.array([(0, i, i + 1) for i in range(1, k - 1)])
            self.add(p[0][:k], fan, mat, None, tone)
            self.add(p[-1][:k], fan[:, ::-1], mat, None, tone)

    # --- the result

    def arrays(self, longest=None):
        v, t = np.concatenate(self.v), np.concatenate(self.t)
        uv, mat, tone = np.concatenate(self.uv), np.concatenate(self.mat), np.concatenate(self.tone)
        area = np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
        keep = area > 1e-10
        t, mat, tone = t[keep], mat[keep], tone[keep]
        if longest:
            v, uv, t, mat, tone = divide(v, uv, t, mat, tone, longest)
        return v, uv, t, mat, tone


def _area(o):
    n = np.roll(o, -1, 0)
    return np.sum(o[:, 0] * n[:, 1] - n[:, 0] * o[:, 1])


def divide(v, uv, t, mat, tone, longest):
    """Halves edges until none is longer than `longest`, a number or a function of (points) -> lengths."""
    limit = longest if callable(longest) else (lambda p: np.full(len(p), longest))
    for _ in range(12):
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
        edges, back = np.unique(e, axis=0, return_inverse=True)
        back = back.reshape(-1)
        middle = (v[edges[:, 0]] + v[edges[:, 1]]) / 2
        # Edges in the same place have to split alike, whatever their seams, which their positions see to.
        split = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1) > limit(middle)
        if not split.any():
            break
        fresh = np.full(len(edges), -1)
        fresh[split] = len(v) + np.arange(split.sum())
        v = np.concatenate([v, middle[split]])
        uv = np.concatenate([uv, (uv[edges[split, 0]] + uv[edges[split, 1]]) / 2])
        m = fresh[back].reshape(3, -1).T
        n = (m >= 0).sum(1)
        parts, ids = [t[n == 0]], [np.nonzero(n == 0)[0]]
        three = np.nonzero(n == 3)[0]
        a, b = t[three], m[three]
        for q in ((a[:, 0], b[:, 0], b[:, 2]), (b[:, 0], a[:, 1], b[:, 1]), (b[:, 2], b[:, 1], a[:, 2]), (b[:, 0], b[:, 1], b[:, 2])):
            parts.append(np.stack(q, 1)), ids.append(three)
        for k in range(3):
            i0, i1, i2 = k, (k + 1) % 3, (k + 2) % 3
            one = np.nonzero((n == 1) & (m[:, k] >= 0))[0]
            a, b = t[one], m[one]
            parts += [np.stack((a[:, i0], b[:, i0], a[:, i2]), 1), np.stack((b[:, i0], a[:, i1], a[:, i2]), 1)]
            ids += [one, one]
            two = np.nonzero((n == 2) & (m[:, k] < 0))[0]  # Edges i1 and i2 split, edge i0 does not.
            a, b = t[two], m[two]
            parts += [np.stack((b[:, i1], a[:, i2], b[:, i2]), 1)]
            parts += [np.stack((a[:, i0], a[:, i1], b[:, i1]), 1), np.stack((a[:, i0], b[:, i1], b[:, i2]), 1)]
            ids += [two] * 3
        ids = np.concatenate(ids)
        t, mat, tone = np.concatenate(parts), mat[ids], tone[ids]
    return v, uv, t, mat, tone


def corner_normals(v, t, mat, angle=52.0):
    """Normals per corner: averages, by area, of the faces around a point that lie within an angle of each other. Wires
    are round, however few sides they have."""
    cross = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    n = unit(cross)
    _, point = np.unique(np.round(v * 2e4).astype(np.int64), axis=0, return_inverse=True)
    corners = point.reshape(-1)[t].ravel()
    face = np.repeat(np.arange(len(t)), 3)
    order = np.argsort(corners, kind="stable")
    c, f = corners[order], face[order]
    start = np.nonzero(np.r_[True, c[1:] != c[:-1]])[0]
    size = np.diff(np.r_[start, len(c)])
    group = np.repeat(np.arange(len(start)), size)
    reps = size[group]
    a = np.repeat(np.arange(len(c)), reps)
    b = np.arange(len(a)) - np.repeat(np.r_[0, reps.cumsum()[:-1]], reps) + np.repeat(start[group], reps)
    near = np.einsum("ij,ij->i", n[f[a]], n[f[b]]) > math.cos(math.radians(angle))
    thin = np.isin(mat, [ID["wire"], ID["filament"]])
    near |= thin[f[a]] & thin[f[b]]
    total = np.zeros((len(c), 3))
    np.add.at(total, a[near], cross[f[b[near]]])
    out = np.zeros_like(total)
    out[order] = unit(total)
    return out.reshape(-1, 3, 3)
