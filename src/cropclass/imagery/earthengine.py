"""Sentinel-2 / Sentinel-1 seasonal time-series stacks on Google Earth Engine.

The stack has one band per (variable, period), named ``<VAR>_p<NN>``, where
``NN`` is the 1-based period index within the season (``p01`` = first month).
Relative period names let a model trained on one season be applied to another.
"""

from __future__ import annotations

from dataclasses import dataclass

import ee
import pandas as pd

from cropclass.utils.logging import get_logger
from cropclass.utils.net import use_system_truststore

log = get_logger(__name__)

S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_SCORE_PLUS = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
S1_COLLECTION = "COPERNICUS/S1_GRD"

# Spectral indices on surface reflectance scaled to [0, 1].
INDEX_EXPRESSIONS: dict[str, str] = {
    "NDVI": "(B8 - B4) / (B8 + B4)",
    "EVI": "2.5 * (B8 - B4) / (B8 + 6 * B4 - 7.5 * B2 + 1)",
    "SAVI": "1.5 * (B8 - B4) / (B8 + B4 + 0.5)",
    "GNDVI": "(B8 - B3) / (B8 + B3)",
    "NDRE": "(B8A - B5) / (B8A + B5)",
    "CIre": "B7 / B5 - 1",
    "NDMI": "(B8 - B11) / (B8 + B11)",
    "NDWI": "(B3 - B8) / (B3 + B8)",
    "NDYI": "(B3 - B2) / (B3 + B2)",  # yellowness - mustard flowering
    "PSRI": "(B4 - B2) / B6",  # senescence
}

INDEX_DESCRIPTIONS: dict[str, str] = {
    "NDVI": "Normalized Difference Vegetation Index",
    "EVI": "Enhanced Vegetation Index",
    "SAVI": "Soil-Adjusted Vegetation Index",
    "GNDVI": "Green NDVI",
    "NDRE": "Normalized Difference Red-Edge",
    "CIre": "Red-edge Chlorophyll Index",
    "NDMI": "Normalized Difference Moisture Index",
    "NDWI": "Normalized Difference Water Index",
    "NDYI": "Normalized Difference Yellowness Index",
    "PSRI": "Plant Senescence Reflectance Index",
}


def initialize(project: str) -> None:
    """Initialise Earth Engine with the OS trust store and the given Cloud project."""
    use_system_truststore()
    try:
        ee.Initialize(project=project, opt_url="https://earthengine-highvolume.googleapis.com")
    except Exception:  # first run on a machine: interactive auth
        ee.Authenticate()
        ee.Initialize(project=project, opt_url="https://earthengine-highvolume.googleapis.com")
    log.info(f"Earth Engine initialised (project=[bold]{project}[/bold])")


@dataclass(frozen=True)
class Period:
    index: int
    start: pd.Timestamp
    end: pd.Timestamp

    @property
    def tag(self) -> str:
        return f"p{self.index:02d}"

    @property
    def label(self) -> str:
        return self.start.strftime("%b %Y")


def season_periods(start: str, end: str, months: int = 1) -> list[Period]:
    """Split ``[start, end]`` into consecutive periods of ``months`` length."""
    starts = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=f"{months}MS")
    periods = []
    for i, s in enumerate(starts, 1):
        e = min(s + pd.DateOffset(months=months), pd.Timestamp(end) + pd.Timedelta(days=1))
        periods.append(Period(i, s, e))
    return periods


# --------------------------------------------------------------------------- S2
def _s2_masked(region: ee.Geometry, start: str, end: str, cs_threshold: float) -> ee.ImageCollection:
    cs = ee.ImageCollection(CLOUD_SCORE_PLUS).filterBounds(region).filterDate(start, end)
    s2 = (
        ee.ImageCollection(S2_COLLECTION)
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 80))
        .linkCollection(cs, ["cs_cdf"])
    )

    def _mask(img: ee.Image) -> ee.Image:
        clear = img.select("cs_cdf").gte(cs_threshold)
        refl = img.select("B.*").divide(10000)
        return refl.updateMask(clear).copyProperties(img, ["system:time_start"])

    return s2.map(_mask)


def add_indices(img: ee.Image, indices: list[str]) -> ee.Image:
    bands = {b: img.select(b) for b in ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]}
    out = [img.expression(INDEX_EXPRESSIONS[name], bands).rename(name) for name in indices]
    return img.addBands(ee.Image.cat(out))


def s2_stack(
    region: ee.Geometry,
    periods: list[Period],
    bands: list[str],
    indices: list[str],
    cs_threshold: float = 0.6,
) -> ee.Image:
    """Monthly median composites of bands + indices, concatenated over the season."""
    coll = _s2_masked(region, str(periods[0].start.date()), str(periods[-1].end.date()), cs_threshold)
    variables = bands + indices
    images = []
    for p in periods:
        comp = coll.filterDate(str(p.start.date()), str(p.end.date())).median()
        comp = add_indices(comp, indices).select(variables)
        images.append(comp.rename([f"{v}_{p.tag}" for v in variables]))
    return ee.Image.cat(images).toFloat()


# --------------------------------------------------------------------------- S1
def s1_stack(region: ee.Geometry, periods: list[Period]) -> ee.Image:
    """Monthly median VV, VH (dB) and VH-VV ratio from Sentinel-1 IW GRD."""
    coll = (
        ee.ImageCollection(S1_COLLECTION)
        .filterBounds(region)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .select(["VV", "VH"])
    )
    images = []
    for p in periods:
        m = coll.filterDate(str(p.start.date()), str(p.end.date())).median()
        m = m.addBands(m.select("VH").subtract(m.select("VV")).rename("VHVV"))
        images.append(m.select(["VV", "VH", "VHVV"]).rename([f"{v}_{p.tag}" for v in ["VV", "VH", "VHVV"]]))
    return ee.Image.cat(images).toFloat()


def feature_stack(
    region: ee.Geometry,
    periods: list[Period],
    bands: list[str],
    indices: list[str],
    use_s1: bool = True,
    cs_threshold: float = 0.6,
) -> ee.Image:
    img = s2_stack(region, periods, bands, indices, cs_threshold)
    if use_s1:
        img = img.addBands(s1_stack(region, periods))
    return img


def s2_composite_rgb(region: ee.Geometry, start: str, end: str, cs_threshold: float = 0.6) -> ee.Image:
    """Single cloud-free composite (bands + indices) for maps."""
    coll = _s2_masked(region, start, end, cs_threshold)
    return add_indices(coll.median(), list(INDEX_EXPRESSIONS))


# ------------------------------------------------------------------ AOI rasters
def download_aoi_timeseries(
    bounds: tuple[float, float, float, float],
    periods: list[Period],
    out_dir,
    scale: int = 10,
    cs_threshold: float = 0.6,
) -> list:
    """Monthly S2 composites over the AOI as GeoTIFFs (B4,B3,B2,B8,NDVI,NDYI).

    Used for maps. Months without any clear observation are
    gap-filled from the neighbouring months (nearest in time) so every frame
    has imagery; the per-pixel source month is not tracked (visual use only).
    """
    from pathlib import Path

    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w, s, e, n = bounds
    region = ee.Geometry.Rectangle([w, s, e, n])
    lon, lat = (w + e) / 2, (s + n) / 2
    epsg = (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1
    # Snap a UTM grid to the AOI.
    import pyproj

    tr = pyproj.Transformer.from_crs(4326, epsg, always_xy=True)
    xs, ys = tr.transform([w, e, w, e], [s, s, n, n])
    x0, y0 = np.floor(min(xs) / scale) * scale, np.ceil(max(ys) / scale) * scale
    width = int(np.ceil((max(xs) - x0) / scale))
    height = int(np.ceil((y0 - min(ys)) / scale))
    grid = {
        "dimensions": {"width": width, "height": height},
        "affineTransform": {"scaleX": scale, "shearX": 0, "translateX": x0, "shearY": 0, "scaleY": -scale, "translateY": y0},
        "crsCode": f"EPSG:{epsg}",
    }
    bands = ["B4", "B3", "B2", "B8", "NDVI", "NDYI"]
    coll = _s2_masked(region, str(periods[0].start.date()), str(periods[-1].end.date()), cs_threshold)
    paths = []
    for p in periods:
        mid = p.start + (p.end - p.start) / 2
        # Primary: the month itself; fallback: +-1 month window for gaps.
        prim = add_indices(coll.filterDate(str(p.start.date()), str(p.end.date())).median(), ["NDVI", "NDYI"])
        wide = add_indices(
            coll.filterDate(str((mid - pd.Timedelta(days=45)).date()), str((mid + pd.Timedelta(days=45)).date())).median(),
            ["NDVI", "NDYI"],
        )
        img = prim.select(bands).unmask(wide.select(bands)).toFloat()
        arr = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": grid})
        data = np.stack([arr[b] for b in bands]).astype("float32")
        path = out_dir / f"s2_{p.tag}_{p.start:%Y_%m}.tif"
        with rasterio.open(
            path, "w", driver="GTiff", width=width, height=height, count=len(bands), dtype="float32",
            crs=f"EPSG:{epsg}", transform=from_origin(x0, y0, scale, scale), compress="DEFLATE",
        ) as dst:
            dst.write(data)
            dst.descriptions = tuple(bands)
            dst.update_tags(period=p.label)
        paths.append(path)
        log.info(f"S2 composite {p.label} -> {path.name}")
    return paths
