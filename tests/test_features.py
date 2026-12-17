import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from cropclass.features.phenology import phenology_features, series
from cropclass.features.zonal import _spatial_chunks
from cropclass.imagery.earthengine import season_periods


def test_season_periods_monthly():
    p = season_periods("2021-10-01", "2022-04-30", 1)
    assert [x.tag for x in p] == [f"p{i:02d}" for i in range(1, 8)]
    assert p[0].label == "Oct 2021" and p[-1].label == "Apr 2022"


def _ndvi_frame():
    curve = np.array([0.3, 0.25, 0.5, 0.8, 0.85, 0.4, 0.2])
    df = pd.DataFrame({f"NDVI_p{i + 1:02d}_mean": [v, np.nan if i == 3 else v] for i, v in enumerate(curve)})
    return df, curve


def test_series_order_and_phenology():
    df, curve = _ndvi_frame()
    assert list(series(df, "NDVI").columns) == [f"NDVI_p{i:02d}_mean" for i in range(1, 8)]
    ph = phenology_features(df)
    assert np.isclose(ph.loc[0, "NDVI_max"], 0.85)
    assert ph.loc[0, "NDVI_peak_period"] == 5
    assert ph.loc[1, "NDVI_valid_periods"] == 6  # one gap, interpolated
    assert np.isfinite(ph.loc[1, "NDVI_auc"])


def test_spatial_chunks_partition():
    g = gpd.GeoDataFrame({"field_id": range(1000)}, geometry=[box(x, y, x + 0.01, y + 0.01)
                         for x, y in np.random.default_rng(0).random((1000, 2)) * 5], crs=4326)
    chunks = _spatial_chunks(g, 150)
    ids = np.concatenate([c["field_id"].to_numpy() for c in chunks])
    assert sorted(ids) == list(range(1000))
    assert max(len(c) for c in chunks) <= 150
