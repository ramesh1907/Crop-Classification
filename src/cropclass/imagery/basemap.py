"""Very-high-resolution basemap download (XYZ tiles -> georeferenced GeoTIFF).

Providers
---------
* ``esri``   - Esri World Imagery (Maxar / Airbus composites)
* ``google`` - Google Satellite
* ``bing``   - Bing Aerial

**Licensing.** Basemap imagery is licensed by its provider. Tracing or deriving
vector data from Google imagery is not permitted under the Google Maps Platform
terms; Esri and Bing have their own conditions. Check the terms (or license
imagery, e.g. from a commercial VHR provider) before commercial use. The
pipeline only needs an RGB GeoTIFF - any licensed source can be dropped in.
"""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mercantile
import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_bounds
from tqdm import tqdm

from cropclass.utils.logging import get_logger
from cropclass.utils.net import http_session

log = get_logger(__name__)

PROVIDERS = {
    "esri": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    "google": "https://mt{s}.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
    "bing": "https://ecn.t{s}.tiles.virtualearth.net/tiles/a{q}.jpeg?g=1",
}
ATTRIBUTION = {
    "esri": "Imagery: Esri, Maxar, Earthstar Geographics, and the GIS User Community",
    "google": "Imagery: Google, Airbus, Maxar Technologies",
    "bing": "Imagery: Microsoft Bing, Maxar",
}
TILE = 256


def _tile_url(provider: str, t: mercantile.Tile) -> str:
    s = (t.x + t.y) % 4
    return PROVIDERS[provider].format(z=t.z, x=t.x, y=t.y, s=s, q=mercantile.quadkey(t))


def download_basemap(
    bounds: tuple[float, float, float, float],
    zoom: int,
    provider: str,
    out_path: Path,
    workers: int = 16,
) -> Path:
    """Mosaic all tiles covering ``bounds`` (lon/lat) into an EPSG:3857 GeoTIFF."""
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}; choose from {list(PROVIDERS)}")
    w, s, e, n = bounds
    tiles = list(mercantile.tiles(w, s, e, n, zoom))
    xs = sorted({t.x for t in tiles})
    ys = sorted({t.y for t in tiles})
    x0, y0 = xs[0], ys[0]
    W, H = len(xs) * TILE, len(ys) * TILE
    mosaic = np.zeros((H, W, 3), dtype=np.uint8)
    log.info(f"Basemap ({provider}) z{zoom}: {len(tiles)} tiles -> {W}x{H} px")

    session = http_session(pool=workers)

    def _fetch(t: mercantile.Tile) -> None:
        r = session.get(_tile_url(provider, t), timeout=30)
        r.raise_for_status()
        img = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
        oy, ox = (t.y - y0) * TILE, (t.x - x0) * TILE
        mosaic[oy : oy + TILE, ox : ox + TILE] = img

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(tqdm(pool.map(_fetch, tiles), total=len(tiles), desc="basemap tiles", disable=None))

    ul = mercantile.xy_bounds(mercantile.Tile(x0, y0, zoom))
    lr = mercantile.xy_bounds(mercantile.Tile(xs[-1], ys[-1], zoom))
    transform = from_bounds(ul.left, lr.bottom, lr.right, ul.top, W, H)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = dict(
        driver="GTiff", width=W, height=H, count=3, dtype="uint8", crs="EPSG:3857",
        transform=transform, compress="JPEG", photometric="YCBCR", tiled=True,
        blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER",
    )
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(mosaic.transpose(2, 0, 1))
        dst.update_tags(provider=provider, zoom=zoom, attribution=ATTRIBUTION[provider])
        dst.build_overviews([2, 4, 8, 16], rasterio.enums.Resampling.average)
    log.info(f"Basemap written -> {out_path}")
    return out_path
