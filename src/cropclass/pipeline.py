"""End-to-end pipeline steps. Each step is idempotent and caches its output.

    labels -> training-features -> train
    basemap -> delineate -> aoi-features -> predict
    figures
"""

from __future__ import annotations

import json

import geopandas as gpd
import pandas as pd

from cropclass.config import Config
from cropclass.utils.logging import get_logger

log = get_logger(__name__)


# ----------------------------------------------------------------------- paths
class Paths:
    def __init__(self, cfg: Config):
        s = cfg.season_slug
        self.cfg = cfg
        self.labels_raw = cfg.path("raw", "agrifieldnet", mkdir=False)
        self.label_fields = cfg.path("interim", "agrifieldnet_fields.gpkg")
        self.label_chips = cfg.path("interim", "agrifieldnet_chips.gpkg")
        self.train_features = cfg.path("processed", f"training_features_{s}.parquet")
        self.aoi = cfg.path("interim", "aoi.geojson")
        self.basemap = cfg.path("raw", "basemap", f"aoi_{cfg.basemap.provider}_z{cfg.basemap.zoom}.tif")
        self.weights = cfg.path("models", "DelineateAnythingv2.pt")
        self.aoi_fields_raw = cfg.path("interim", "aoi_fields_raw.gpkg")
        self.aoi_fields = cfg.path("processed", "aoi_fields.gpkg")
        self.aoi_features = cfg.path("processed", f"aoi_features_{s}.parquet")
        self.s2_previews = cfg.path("raw", "sentinel2", s, mkdir=False)
        self.model_dir = cfg.path("models", "xgboost", kind="output", mkdir=False)
        self.metrics = cfg.path("metrics", kind="output", mkdir=False)
        self.predictions = cfg.path("predictions", f"aoi_crop_map_{s}.gpkg", kind="output")
        self.figures = cfg.path("figures", kind="output", mkdir=False)
        self.pixel_map = cfg.path("predictions", f"aoi_pixel_baseline_{s}.tif", kind="output")


def _ee(cfg: Config) -> None:
    from cropclass.imagery.earthengine import initialize

    initialize(cfg.earth_engine.project)


# ---------------------------------------------------------------------- steps
def step_labels(cfg: Config, force: bool = False) -> gpd.GeoDataFrame:
    """Download AgriFieldNet ground truth and vectorise surveyed fields."""
    from cropclass.data import agrifieldnet

    p = Paths(cfg)
    if p.label_fields.exists() and not force:
        return gpd.read_file(p.label_fields)
    label_dir = agrifieldnet.download_labels(p.labels_raw, "train")
    fields = agrifieldnet.vectorize_fields(label_dir, "train")
    fields.to_file(p.label_fields, driver="GPKG")
    agrifieldnet.chip_footprints(label_dir, "train").to_file(p.label_chips, driver="GPKG")
    log.info(f"Ground truth: {len(fields):,} fields -> {p.label_fields}")
    return fields


def step_training_features(cfg: Config, force: bool = False) -> pd.DataFrame:
    """Per-field zonal statistics (Earth Engine) for every ground-truth field."""
    from cropclass.features.build import build_feature_table

    p = Paths(cfg)
    if p.train_features.exists() and not force:
        return pd.read_parquet(p.train_features)
    fields = step_labels(cfg)
    fields = fields[fields["n_pixels"] >= cfg.training_data.min_field_pixels]
    _ee(cfg)
    df = build_feature_table(fields, cfg)
    df.to_parquet(p.train_features)
    log.info(f"Training features: {df.shape} -> {p.train_features}")
    return df


def step_aoi(cfg: Config) -> gpd.GeoDataFrame:
    """Square area of interest around the configured centre."""
    from cropclass.data.aoi import square_aoi

    p = Paths(cfg)
    aoi = square_aoi(*cfg.aoi.center, cfg.aoi.size_km, name=cfg.aoi.name)
    aoi.to_file(p.aoi, driver="GeoJSON")
    return aoi


def step_basemap(cfg: Config, force: bool = False):
    """Download the very-high-resolution RGB basemap of the AOI."""
    from cropclass.imagery.basemap import download_basemap

    p = Paths(cfg)
    if p.basemap.exists() and not force:
        return p.basemap
    aoi = step_aoi(cfg)
    download_basemap(aoi.total_bounds, cfg.basemap.zoom, cfg.basemap.provider, p.basemap)
    return p.basemap


def step_delineate(cfg: Config, force: bool = False) -> gpd.GeoDataFrame:
    """Delineate field boundaries with Delineate Anything v2 and clean them."""
    from cropclass.segmentation.delineate import FieldDelineator, clean_fields

    p = Paths(cfg)
    if p.aoi_fields.exists() and not force:
        return gpd.read_file(p.aoi_fields)
    basemap = step_basemap(cfg)
    sc = cfg.segmentation
    if not p.aoi_fields_raw.exists() or force:
        model = FieldDelineator(
            sc.weights_url, p.weights, conf=sc.confidence, iou=sc.iou,
            channel_order=sc.channel_order,
        )
        raw = model.delineate(
            basemap, tile_size=sc.tile_size, overlap=sc.overlap, input_resolution_m=sc.input_resolution_m,
            preprocessing=sc.preprocessing,
        )
        raw.to_file(p.aoi_fields_raw, driver="GPKG")
    raw = gpd.read_file(p.aoi_fields_raw)
    aoi = step_aoi(cfg)
    fields = clean_fields(raw, aoi, sc)
    fields.to_file(p.aoi_fields, driver="GPKG")
    log.info(f"Delineated {len(fields):,} fields covering {fields['area_ha'].sum():,.0f} ha")
    return fields


def step_aoi_features(cfg: Config, force: bool = False) -> pd.DataFrame:
    """Per-field zonal statistics (Earth Engine) for every delineated AOI field."""
    from cropclass.features.build import build_feature_table

    p = Paths(cfg)
    if p.aoi_features.exists() and not force:
        return pd.read_parquet(p.aoi_features)
    fields = step_delineate(cfg)
    _ee(cfg)
    df = build_feature_table(fields, cfg)
    df.to_parquet(p.aoi_features)
    log.info(f"AOI features: {df.shape} -> {p.aoi_features}")
    return df


def step_s2_previews(cfg: Config, force: bool = False) -> list:
    """Monthly Sentinel-2 composites of the AOI (for maps)."""
    from cropclass.imagery.earthengine import download_aoi_timeseries, season_periods

    p = Paths(cfg)
    existing = sorted(p.s2_previews.glob("s2_p*.tif")) if p.s2_previews.exists() else []
    if existing and not force:
        return existing
    _ee(cfg)
    w, s, e, n = step_aoi(cfg).total_bounds
    pad = 0.004
    periods = season_periods(cfg.season.start, cfg.season.end, cfg.season.period_months)
    return download_aoi_timeseries((w - pad, s - pad, e + pad, n + pad), periods, p.s2_previews)


def step_train(cfg: Config) -> dict:
    """Spatial cross-validation, final XGBoost model, SHAP and ablation study."""
    from cropclass.modeling.dataset import make_training_set
    from cropclass.modeling.train import train_and_evaluate

    p = Paths(cfg)
    ts = make_training_set(step_labels(cfg), step_training_features(cfg), cfg)
    log.info(f"Training set: {len(ts.y):,} fields, {ts.y.nunique()} classes, {ts.X.shape[1]} features")
    report = train_and_evaluate(ts, cfg, p.model_dir, p.metrics)
    return report


def step_predict(cfg: Config) -> gpd.GeoDataFrame:
    """Classify AOI fields and write the crop map + area summary."""
    from cropclass.modeling.predict import predict_fields

    p = Paths(cfg)
    fields = step_delineate(cfg)
    feats = step_aoi_features(cfg)
    out = predict_fields(fields, feats, p.model_dir)
    out.to_file(p.predictions, driver="GPKG")
    out.to_file(p.predictions.with_suffix(".geojson"), driver="GeoJSON")  # web / client friendly
    summary = (
        out.groupby("crop")
        .agg(fields=("field_id", "size"), area_ha=("area_ha", "sum"), mean_confidence=("confidence", "mean"))
        .sort_values("area_ha", ascending=False)
    )
    p.metrics.mkdir(parents=True, exist_ok=True)
    summary.to_csv(p.metrics / "aoi_crop_area_summary.csv")
    log.info(f"Predictions -> {p.predictions}\n{summary.round(2).to_string()}")
    return out


def step_figures(cfg: Config) -> None:
    """Render all static figures to outputs/figures."""
    from cropclass.viz.figures import make_all_figures

    make_all_figures(cfg, Paths(cfg))


def step_pixel_baseline(cfg: Config, force: bool = False):
    """Pixel-by-pixel classification of the AOI (the traditional approach), for comparison."""
    from cropclass.modeling.pixel_baseline import run_pixel_baseline

    p = Paths(cfg)
    if p.pixel_map.exists() and not force:
        return p.pixel_map
    _ee(cfg)
    grid_like = sorted(step_s2_previews(cfg))[0]
    return run_pixel_baseline(cfg, step_labels(cfg), step_aoi(cfg), grid_like, p.pixel_map, p.metrics / "pixel_baseline.csv",
                              cfg.path("processed", f"pixel_samples_{cfg.season_slug}.parquet"))


STEPS = {
    "labels": step_labels,
    "training-features": step_training_features,
    "basemap": step_basemap,
    "delineate": step_delineate,
    "aoi-features": step_aoi_features,
    "train": step_train,
    "predict": step_predict,
    "s2-previews": step_s2_previews,
    "figures": step_figures,
    "pixel-baseline": step_pixel_baseline,
}


def run_all(cfg: Config) -> None:
    for name, fn in STEPS.items():
        log.info(f"[bold cyan]>>> step: {name}[/bold cyan]")
        fn(cfg)
    log.info(json.dumps({"status": "done", "outputs": str(cfg.output_dir)}))
