"""Typed configuration loaded from YAML (``configs/*.yaml``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]


class ProjectCfg(BaseModel):
    name: str
    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")
    random_seed: int = 42


class EarthEngineCfg(BaseModel):
    project: str
    max_concurrent_requests: int = 12


class TrainingDataCfg(BaseModel):
    source: Literal["agrifieldnet"] = "agrifieldnet"
    min_field_pixels: int = 4
    min_samples_per_class: int = 45
    exclude_classes: list[str] = Field(default_factory=list)


class SeasonCfg(BaseModel):
    name: str
    start: str
    end: str
    period_months: int = 1


class AoiCfg(BaseModel):
    name: str
    center: tuple[float, float]
    size_km: float = 4.5


class BasemapCfg(BaseModel):
    provider: Literal["esri", "google", "bing"] = "esri"
    zoom: int = 17


class SegmentationCfg(BaseModel):
    weights_url: str
    tile_size: int = 512
    overlap: float = 0.5
    confidence: float = 0.15
    iou: float = 0.5
    input_resolution_m: float | None = 3.6
    preprocessing: Literal["none", "percentile", "clahe"] = "clahe"
    channel_order: Literal["rgb", "bgr"] = "rgb"
    min_area_m2: float = 1000
    min_compactness: float = 0.2
    max_area_m2: float = 300000
    simplify_tolerance_m: float = 1.0
    inner_buffer_m: float = 0.0


class FeaturesCfg(BaseModel):
    s2_bands: list[str]
    indices: list[str]
    use_sentinel1: bool = True
    statistics: list[Literal["mean", "median"]] = Field(default_factory=lambda: ["mean", "median"])
    cloud_score_threshold: float = 0.6
    scale_m: int = 10
    chunk_size: int = 150


class ModelCfg(BaseModel):
    cv_folds: int = 5
    spatial_block_deg: float = 0.05
    class_weighting: Literal["none", "balanced", "balanced_sqrt"] = "balanced_sqrt"
    params: dict[str, Any] = Field(default_factory=dict)


class VizCfg(BaseModel):
    dpi: int = 220


class Config(BaseModel):
    project: ProjectCfg
    earth_engine: EarthEngineCfg
    training_data: TrainingDataCfg
    season: SeasonCfg
    aoi: AoiCfg
    basemap: BasemapCfg
    segmentation: SegmentationCfg
    features: FeaturesCfg
    model: ModelCfg
    viz: VizCfg = VizCfg()

    # ---------------------------------------------------------------- paths
    @property
    def data_dir(self) -> Path:
        return _abs(self.project.data_dir)

    @property
    def output_dir(self) -> Path:
        return _abs(self.project.output_dir)

    def path(self, *parts: str, kind: Literal["data", "output"] = "data", mkdir: bool = True) -> Path:
        """Resolve a path under ``data/`` or ``outputs/`` (parent dirs created)."""
        base = self.data_dir if kind == "data" else self.output_dir
        p = base.joinpath(*parts)
        if mkdir:
            p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def season_slug(self) -> str:
        return self.season.name.lower().replace(" ", "_").replace("-", "_")


def _abs(p: Path) -> Path:
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: str | Path = "configs/default.yaml", overrides: dict[str, Any] | None = None) -> Config:
    """Load a YAML config; ``overrides`` uses dotted keys, e.g. ``{"season.start": "2022-10-01"}``."""
    path = _abs(Path(path))
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    for key, value in (overrides or {}).items():
        node = raw
        *parents, leaf = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        node[leaf] = value
    return Config.model_validate(raw)
