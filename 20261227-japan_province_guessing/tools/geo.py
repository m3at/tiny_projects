# /// script
# requires-python = ">=3.11"
# dependencies = ["shapely>=2.1", "numpy", "pillow", "scipy", "requests"]
# ///
"""Build simplified borders and a relief texture. Run with uv run tools/geo.py."""

import io
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import shapely as sh
from PIL import Image
from scipy.ndimage import map_coordinates

DEST = Path(__file__).resolve().parents[1] / "public"
CACHE = Path(tempfile.gettempdir()) / "japan-terrain"
CACHE.mkdir(exist_ok=True)
SIZE = 2048


def download(name, url):
    path = CACHE / name
    if not path.exists():
        for attempt in range(3):
            try:
                response = requests.get(url, timeout=15)
                response.raise_for_status()
                path.write_bytes(response.content)
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
    return path.read_bytes()


def keep(i, p):
    # Omit minor islets and distant archipelagos for the game's insets.
    x, y = p.centroid.coords[0]
    return (
        p.area > 0.001
        and x < 145.9
        and (i != 13 or y > 34.5)
        and (i != 46 or y > 29.5)
        and (i != 47 or 126 < x < 130)
    )


def borders():
    url = "https://raw.githubusercontent.com/dataofjapan/land/master/japan.geojson"
    features = json.loads(download("japan.geojson", url))["features"]
    shapes = []
    for f in sorted(features, key=lambda f: f["properties"]["id"]):
        i = f["properties"]["id"]
        assert i == len(shapes) + 1
        parts = sh.get_parts(sh.geometry.shape(f["geometry"]))
        shapes.append(
            sh.MultiPolygon(
                sorted((p for p in parts if keep(i, p)), key=lambda p: -p.area)
            )
        )
    shapes = sh.coverage_simplify(shapes, 0.009)
    shapes = sh.set_precision(shapes, 0.0001)
    assert sh.coverage_is_valid(shapes) and len(shapes) == 47
    output = []
    for i, shape in enumerate(shapes, 1):
        polygons = sorted(sh.get_parts(shape), key=lambda p: -p.area)
        geom = sh.orient_polygons(sh.MultiPolygon(polygons))
        output.append(
            {
                "type": "Feature",
                "properties": {"id": i},
                "geometry": sh.geometry.mapping(geom),
            }
        )
    data = {"type": "FeatureCollection", "features": output}
    (DEST / "geo.json").write_text(json.dumps(data, separators=(",", ":")))
    return shapes


def get_tile(xy):
    x, y = xy
    url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/8/{x}/{y}.png"
    png = download(f"{x}-{y}.png", url)
    rgb = np.asarray(Image.open(io.BytesIO(png)), dtype=np.float32)
    return xy, (rgb[..., 0] - 128) * 256 + rgb[..., 1]


def relief(shapes):
    # Reproject Terrarium tiles to a north-up linear lon/lat texture.
    t = (np.arange(SIZE) + 0.5) / SIZE
    x = (122 + 24 * t + 180) * 256 / 360
    y = (1 - np.arcsinh(np.tan(np.radians(46 - 22 * t))) / np.pi) * 128
    tx, ty = int(x[0]), int(y[0])
    terrain = np.zeros(
        ((int(y[-1]) - ty + 1) * 256, (int(x[-1]) - tx + 1) * 256), np.float32
    )
    land = sh.union_all(shapes)
    sh.prepare(land)

    def lat(j):
        return np.degrees(np.arctan(np.sinh(np.pi * (1 - j / 128))))

    tiles = [
        (i, j)
        for i in range(tx, int(x[-1]) + 1)
        for j in range(ty, int(y[-1]) + 1)
        if sh.intersects(
            land,
            sh.box(
                i * 360 / 256 - 180, lat(j + 1), (i + 1) * 360 / 256 - 180, lat(j)
            ).buffer(0.05),
        )
    ]
    with ThreadPoolExecutor(8) as pool:
        for (i, j), tile in pool.map(get_tile, tiles):
            a, b = (j - ty) * 256, (i - tx) * 256
            terrain[a : a + 256, b : b + 256] = tile
    coords = np.meshgrid((y - ty) * 256 - 0.5, (x - tx) * 256 - 0.5, indexing="ij")
    heights = map_coordinates(terrain, coords, order=1)
    assert 3100 < heights.max() < 4100
    Image.fromarray(np.clip(np.rint(heights / 16), 0, 255).astype("uint8")).save(
        DEST / "geo.png"
    )


if __name__ == "__main__":
    relief(borders())
