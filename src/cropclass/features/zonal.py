"""Object-based features: per-field zonal statistics computed on Earth Engine.

For every field polygon and every band of the seasonal stack, the mean and/or
median of all 10 m pixels whose centre falls inside the polygon is computed.
Fields are processed in spatially compact chunks so that each request only
touches a few Sentinel-2 tiles, and chunks run concurrently.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
from tqdm import tqdm

from cropclass.imagery.earthengine import Period, feature_stack
from cropclass.utils.logging import get_logger

log = get_logger(__name__)

_REDUCERS = {"mean": ee.Reducer.mean, "median": ee.Reducer.median}


def _reducer(stats: list[str]) -> ee.Reducer:
    red = _REDUCERS[stats[0]]()
    for s in stats[1:]:
        red = red.combine(_REDUCERS[s](), sharedInputs=True)
    return red


def _spatial_chunks(gdf: gpd.GeoDataFrame, chunk_size: int) -> list[gpd.GeoDataFrame]:
    """Order fields along a Morton (Z-order) curve and cut into compact chunks."""
    c = gdf.geometry.representative_point()
    x = ((c.x - c.x.min()) / max(c.x.max() - c.x.min(), 1e-9) * 65535).astype(np.uint32).to_numpy()
    y = ((c.y - c.y.min()) / max(c.y.max() - c.y.min(), 1e-9) * 65535).astype(np.uint32).to_numpy()

    def _part(v: np.ndarray) -> np.ndarray:
        v = v.astype(np.uint64)
        v = (v | (v << 8)) & 0x00FF00FF
        v = (v | (v << 4)) & 0x0F0F0F0F
        v = (v | (v << 2)) & 0x33333333
        v = (v | (v << 1)) & 0x55555555
        return v

    order = np.argsort(_part(x) | (_part(y) << 1), kind="stable")
    g = gdf.iloc[order]
    return [g.iloc[i : i + chunk_size] for i in range(0, len(g), chunk_size)]


def _utm_epsg(lon: float, lat: float) -> int:
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


def _to_fc(chunk: gpd.GeoDataFrame, id_col: str) -> ee.FeatureCollection:
    feats = [
        ee.Feature(ee.Geometry(geom.__geo_interface__), {id_col: str(fid)})
        for fid, geom in zip(chunk[id_col], chunk.geometry)
    ]
    return ee.FeatureCollection(feats)


def zonal_statistics(
    fields: gpd.GeoDataFrame,
    periods: list[Period],
    bands: list[str],
    indices: list[str],
    stats: list[str],
    use_s1: bool = True,
    cs_threshold: float = 0.6,
    scale: int = 10,
    chunk_size: int = 150,
    workers: int = 10,
    id_col: str = "field_id",
) -> pd.DataFrame:
    """Return a DataFrame indexed by ``id_col`` with ``<VAR>_<pNN>_<stat>`` columns."""
    fields = fields.to_crs(4326)
    chunks = _spatial_chunks(fields, chunk_size)
    reducer = _reducer(stats)
    log.info(f"Zonal statistics: {len(fields):,} fields in {len(chunks)} chunks ({', '.join(stats)})")

    def _run(chunk: gpd.GeoDataFrame) -> list[dict]:
        fc = _to_fc(chunk, id_col)
        region = fc.geometry().bounds(1)
        img = feature_stack(region, periods, bands, indices, use_s1, cs_threshold)
        c = chunk.geometry.union_all().centroid
        crs = f"EPSG:{_utm_epsg(c.x, c.y)}"
        out = img.reduceRegions(collection=fc, reducer=reducer, scale=scale, crs=crs, tileScale=4)
        out = out.map(lambda f: ee.Feature(None, f.toDictionary()))
        for attempt in range(4):
            try:
                return [f["properties"] for f in out.getInfo()["features"]]
            except ee.EEException as exc:  # transient quota / timeout errors
                if attempt == 3:
                    raise
                log.warning(f"EE retry {attempt + 1}: {str(exc)[:120]}")
        return []

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run, ch) for ch in chunks]
        for f in tqdm(as_completed(futures), total=len(futures), desc="EE zonal stats", disable=None):
            rows.extend(f.result())

    df = pd.DataFrame(rows).set_index(id_col)
    df.index = df.index.astype(fields[id_col].dtype)
    if len(stats) == 1:  # single reducer -> EE omits the suffix
        df.columns = [f"{c}_{stats[0]}" for c in df.columns]
    return df.reindex(fields[id_col]).astype("float32")
