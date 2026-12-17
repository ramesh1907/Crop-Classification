"""Training table preparation: label cleaning, class merging and spatial blocks."""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd

from cropclass.config import Config


@dataclass
class TrainingSet:
    X: pd.DataFrame
    y: pd.Series  # string class names
    groups: pd.Series  # spatial block id per sample
    meta: gpd.GeoDataFrame  # field geometry + attributes


def filter_fields(fields: gpd.GeoDataFrame, cfg: Config) -> gpd.GeoDataFrame:
    """Drop tiny fields, excluded crops and crops with too few surveyed fields.

    Rare crops are *dropped* rather than merged into an "Other" class: a
    heterogeneous catch-all class scored ~0 F1 and degraded the others.
    """
    td = cfg.training_data
    f = fields[(fields["n_pixels"] >= td.min_field_pixels) & ~fields["crop"].isin(td.exclude_classes)].copy()
    counts = f["crop"].value_counts()
    f = f[f["crop"].isin(counts[counts >= td.min_samples_per_class].index)]
    f["label"] = f["crop"]
    return f


def spatial_blocks(gdf: gpd.GeoDataFrame, block_deg: float) -> pd.Series:
    """Assign each field to a square block of ``block_deg`` degrees (for grouped CV)."""
    c = gdf.geometry.representative_point()
    bx = np.floor(c.x / block_deg).astype(int)
    by = np.floor(c.y / block_deg).astype(int)
    return pd.Series(bx.astype(str) + "_" + by.astype(str), index=gdf.index, name="block")


def make_training_set(fields: gpd.GeoDataFrame, features: pd.DataFrame, cfg: Config) -> TrainingSet:
    f = filter_fields(fields, cfg).set_index("field_id")
    X = features.reindex(f.index)
    keep = X.notna().mean(axis=1) > 0.5  # need at least half the features observed
    f, X = f[keep], X[keep]
    groups = spatial_blocks(f, cfg.model.spatial_block_deg)
    return TrainingSet(X=X, y=f["label"], groups=groups, meta=f)
