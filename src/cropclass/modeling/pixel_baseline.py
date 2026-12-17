"""Pixel-based baseline: the traditional satellite approach, for comparison.

Same Sentinel-1/2 monthly stack, same surveyed fields and same XGBoost settings
as the object-based model, but every 10 m pixel is classified on its own with no
field boundaries. The result is a class raster over the AOI, used to show the
difference (mixed pixels within one farm, noisy area estimates) in the map video.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import transform_bounds
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from cropclass.config import Config
from cropclass.features.zonal import _spatial_chunks, _utm_epsg
from cropclass.imagery.earthengine import feature_stack, season_periods
from cropclass.modeling.dataset import filter_fields, spatial_blocks
from cropclass.modeling.train import _device, _model, sample_weights
from cropclass.utils.logging import get_logger

log = get_logger(__name__)
NODATA = -9999.0


def _stack(cfg: Config, region: ee.Geometry) -> ee.Image:
    f = cfg.features
    periods = season_periods(cfg.season.start, cfg.season.end, cfg.season.period_months)
    return feature_stack(region, periods, f.s2_bands, f.indices, f.use_sentinel1, f.cloud_score_threshold)


def sample_training_pixels(fields: gpd.GeoDataFrame, cfg: Config, workers: int = 8) -> pd.DataFrame:
    """Every 10 m pixel inside each surveyed field, with its label."""
    fields = fields.to_crs(4326)
    chunks = _spatial_chunks(fields, 60)

    def _run(chunk: gpd.GeoDataFrame) -> pd.DataFrame:
        fc = ee.FeatureCollection([
            ee.Feature(ee.Geometry(g.__geo_interface__), {"field_id": int(i), "label": str(lab)})
            for i, g, lab in zip(chunk["field_id"], chunk.geometry, chunk["label"])
        ])
        img = _stack(cfg, fc.geometry().bounds(1)).unmask(NODATA)
        c = chunk.geometry.union_all().centroid
        out = img.sampleRegions(collection=fc, properties=["field_id", "label"], scale=cfg.features.scale_m,
                                projection=f"EPSG:{_utm_epsg(c.x, c.y)}", tileScale=4, geometries=False)
        for attempt in range(4):
            try:
                return ee.data.computeFeatures({"expression": out, "fileFormat": "PANDAS_DATAFRAME"})
            except ee.EEException as exc:
                if attempt == 3:
                    raise
                log.warning(f"EE retry {attempt + 1}: {str(exc)[:120]}")
        return pd.DataFrame()

    parts = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run, ch) for ch in chunks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="EE pixel samples", disable=None):
            parts.append(fut.result())
    return pd.concat(parts, ignore_index=True).drop(columns=["geo"], errors="ignore").replace(NODATA, np.nan)


def _cap_per_field(df: pd.DataFrame, max_per_field: int, seed: int) -> pd.DataFrame:
    """At most ``max_per_field`` random pixels per field, so large fields do not dominate."""
    rank = df.sample(frac=1.0, random_state=seed).groupby("field_id").cumcount()
    return df.loc[rank[rank < max_per_field].index].reset_index(drop=True)


def download_aoi_stack(cfg: Config, grid_like: Path, band_names: list[str]) -> tuple[np.ndarray, dict]:
    """The full monthly feature stack on the same 10 m grid as ``grid_like``."""
    with rasterio.open(grid_like) as src:
        prof, t = src.profile.copy(), src.transform
        b4326 = transform_bounds(src.crs, 4326, *src.bounds)
    img = _stack(cfg, ee.Geometry.Rectangle(list(b4326))).unmask(NODATA).toFloat()
    grid = {
        "dimensions": {"width": prof["width"], "height": prof["height"]},
        "affineTransform": {"scaleX": t.a, "shearX": 0, "translateX": t.c, "shearY": 0, "scaleY": t.e, "translateY": t.f},
        "crsCode": prof["crs"].to_string(),
    }
    out = []
    for i in range(0, len(band_names), 30):  # each request well under the 48 MB limit
        sel = band_names[i : i + 30]
        arr = ee.data.computePixels({"expression": img.select(sel), "fileFormat": "NUMPY_NDARRAY", "grid": grid})
        out.extend(arr[b] for b in sel)
    cube = np.stack(out).astype("float32")
    cube[cube == NODATA] = np.nan
    return cube, prof


def run_pixel_baseline(cfg: Config, label_fields: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame, grid_like: Path,
                       out_tif: Path, metrics_csv: Path, samples_cache: Path) -> Path:
    fields = filter_fields(label_fields, cfg)
    if samples_cache.exists():
        raw = pd.read_parquet(samples_cache)
    else:
        raw = sample_training_pixels(fields, cfg)
        samples_cache.parent.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(samples_cache)
    samples = _cap_per_field(raw, 40, cfg.project.random_seed)
    meta = {"field_id", "label"}
    bands = sorted([c for c in samples.columns if c not in meta])
    log.info(f"Pixel samples: {len(samples):,} pixels from {samples['field_id'].nunique():,} fields, {len(bands)} bands")

    classes = sorted(samples["label"].unique())
    y = samples["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    X = samples[bands].to_numpy("float32")
    blocks = spatial_blocks(fields.set_index("field_id"), cfg.model.spatial_block_deg)
    groups = samples["field_id"].map(blocks).to_numpy()
    params = {k: v for k, v in cfg.model.params.items() if k not in ("n_estimators", "early_stopping_rounds", "eval_metric")}
    dev = _device()

    # One spatial hold-out fold: pixel accuracy, and field accuracy by majority vote of a field's pixels.
    tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=cfg.project.random_seed).split(X, y, groups))
    m = _model(params, len(classes), cfg.project.random_seed, dev, n_estimators=420)
    m.fit(X[tr], y[tr], sample_weight=sample_weights(y[tr], cfg.model.class_weighting))
    ho = samples.iloc[te][["field_id"]].assign(true=y[te], pred=m.predict(X[te]))
    vote = ho.groupby("field_id").agg(true=("true", "first"), pred=("pred", lambda s: s.mode().iloc[0]))
    purity = ho.groupby("field_id")["pred"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    res = pd.DataFrame({
        "metric": ["pixel_accuracy", "field_accuracy_majority_vote", "mean_field_purity", "n_test_pixels"],
        "value": [float((ho.pred == ho.true).mean()), float((vote.pred == vote.true).mean()), float(purity.mean()), len(te)],
    })
    res.to_csv(metrics_csv, index=False)
    log.info("Pixel baseline hold-out: " + ", ".join(f"{a}={b:.3f}" for a, b in zip(res.metric, res.value)))

    m = _model(params, len(classes), cfg.project.random_seed, dev, n_estimators=420)
    m.fit(X, y, sample_weight=sample_weights(y, cfg.model.class_weighting))

    cube, prof = download_aoi_stack(cfg, grid_like, bands)
    flat = cube.reshape(len(bands), -1).T
    valid = np.isfinite(flat).mean(axis=1) > 0.5
    cls = np.full(flat.shape[0], 255, dtype="uint8")
    cls[valid] = m.predict(flat[valid]).astype("uint8")
    cls = cls.reshape(cube.shape[1:])
    inside = ~geometry_mask(aoi.to_crs(prof["crs"]).geometry, out_shape=cls.shape, transform=prof["transform"])
    cls[~inside] = 255
    prof.update(count=1, dtype="uint8", nodata=255, compress="DEFLATE")
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_tif, "w", **prof) as dst:
        dst.write(cls, 1)
        dst.update_tags(classes=",".join(classes))
    log.info(f"Pixel-based map -> {out_tif}")
    return out_tif
