"""Writes parts for the page, as src/things/asset.ts reads them: the length of a header, the header in JSON, then streams
of bytes that compress well, all of it gzipped."""

import gzip
import json
import math
import struct

import kit
import numpy as np

LAMP_RANGE = 4.0
# Of the light of lamps, from below, from above, and of occlusion. As in src/things/asset.ts.
LIGHT_STEPS = [63, 63, 63, 15]


def planes(a, delta=True):
    """Differences between neighbours, zigzag, low bytes before high ones."""
    a = np.asarray(a).astype(np.int64)
    if delta:
        a = np.diff(a, axis=0, prepend=a[:1] * 0)
    bits = 32 if np.abs(a).max(initial=0) >= 2**15 else 16
    a = (a + (1 << (bits - 1))) % (1 << bits) - (1 << (bits - 1))
    z = ((a << 1) ^ (a >> (bits - 1))) & ((1 << bits) - 1)
    out = [((z >> s) & 255).astype(np.uint8).T.tobytes() for s in range(0, bits, 8)]
    return b"".join(out), bits // 8


def octahedral(n):
    n = n / np.abs(n).sum(1, keepdims=True)
    fold = (1 - np.abs(n[:, [2, 0]])) * np.where(n[:, [0, 2]] >= 0, 1, -1)
    return np.where(n[:, 1:2] >= 0, n[:, [0, 2]], fold)


def ordered(t, count):
    """Triangles in the order of a walk over neighbours, and vertices in the order of use."""
    of = [[] for _ in range(count)]
    for i, tri in enumerate(t.tolist()):
        for k in tri:
            of[k].append(i)
    tris, done, out = t.tolist(), np.zeros(len(t), bool).tolist(), []
    recent = []
    for seed in range(len(tris)):
        if done[seed]:
            continue
        recent = [seed]
        while recent:
            i = recent.pop()
            if done[i]:
                continue
            done[i] = True
            out.append(i)
            for k in tris[i]:
                for j in of[k]:
                    if not done[j]:
                        recent.append(j)
    t = t[np.array(out)]
    _, first = np.unique(t.ravel(), return_index=True)
    order = t.ravel()[np.sort(first)]
    rank = np.empty(count, np.int64)
    rank[order] = np.arange(len(order))
    return rank[t], order


def write(path, parts):
    header, blob = {"parts": [], "materials": kit.MATERIALS}, []
    at = 0

    def put(data):
        nonlocal at
        blob.append(data)
        at += len(data)
        return [at - len(data), len(data)]

    for part in parts:
        d = part.data
        t, order = ordered(d["t"], len(d["p"]))
        p, low = d["p"][order], d["p"].min(0)
        size = np.maximum(d["p"].max(0) - low, 1e-6)
        uv = d["uv"][order]
        uv_low, uv_size = uv.min(0), max(np.ptp(uv, axis=0).max(), 1e-6)
        n = octahedral(d["n"][order])
        light = np.sqrt(np.clip(d["light"][order] / [LAMP_RANGE, 1, 1, 1], 0, 1))
        # As many steps as it takes: a millimetre for what one comes close to, and less for its twin.
        far = part.name.endswith("~") or part.distant
        step = 0.004 if far else 0.0008
        # Small things keep their thin edges.
        bits = int(np.clip(math.ceil(math.log2(size.max() / step)), 8 if far else 12, 16))
        uv_bits = int(np.clip(math.ceil(math.log2(uv_size / (step * 2))), 6, 16))
        steps = {"position": 2**bits - 1, "uv": 2**uv_bits - 1, "normal": 255 if far else 1023}
        streams = {}
        for name, a in {
            "position": np.round((p - low) / size * steps["position"]),
            "surface": np.stack([d["mat"][order], np.round(d["tone"][order] * 255)], 1),
            "normal": np.round(n * steps["normal"]),
            "uv": np.round((uv - uv_low) / uv_size * steps["uv"]),
            "light": np.round(light * LIGHT_STEPS),
            "index": t.ravel()[:, None],
        }.items():
            data, wide = planes(a)
            streams[name] = [*put(data), wide]
        header["parts"].append(
            {
                "name": part.name,
                "vertices": len(order),
                "indices": t.size,
                "low": low.round(5).tolist(),
                "size": size.round(6).tolist(),
                "uv": [*uv_low.round(4).tolist(), round(float(uv_size), 5)],
                "layer": part.layer,
                "motion": part.motion,
                "steps": steps,
                "streams": streams,
                "instances": [np.asarray(m)[:3].T.round(5).ravel().tolist() for m in part.instances],
            }
        )
    text = json.dumps(header, separators=(",", ":")).encode()
    data = gzip.compress(struct.pack("<I", len(text)) + text + b"".join(blob), 9, mtime=0)
    with open(path, "wb") as f:
        f.write(data)
    total = sum(p["vertices"] for p in header["parts"])
    drawn = sum(p["indices"] // 3 * len(p["instances"]) for p in header["parts"])
    print(f"wrote {path}: {len(data) / 1e3:.0f} kB, {total} vertices, {drawn} triangles drawn", flush=True)
