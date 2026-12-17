"""Assemble the full per-field feature table (zonal stats + phenology metrics)."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd

from cropclass.config import Config
from cropclass.features.phenology import phenology_features
from cropclass.features.zonal import zonal_statistics
from cropclass.imagery.earthengine import season_periods


def build_feature_table(fields: gpd.GeoDataFrame, cfg: Config, id_col: str = "field_id") -> pd.DataFrame:
    fc = cfg.features
    periods = season_periods(cfg.season.start, cfg.season.end, cfg.season.period_months)
    zonal = zonal_statistics(
        fields,
        periods,
        bands=fc.s2_bands,
        indices=fc.indices,
        stats=list(fc.statistics),
        use_s1=fc.use_sentinel1,
        cs_threshold=fc.cloud_score_threshold,
        scale=fc.scale_m,
        chunk_size=fc.chunk_size,
        workers=cfg.earth_engine.max_concurrent_requests,
        id_col=id_col,
    )
    pheno = phenology_features(zonal, stat=fc.statistics[0])
    return pd.concat([zonal, pheno], axis=1)
