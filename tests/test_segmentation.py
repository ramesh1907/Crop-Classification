import geopandas as gpd
import numpy as np
from shapely.geometry import box

from cropclass.config import load_config
from cropclass.data.aoi import square_aoi
from cropclass.segmentation.delineate import clean_fields, percentile_stretch, preprocess


def test_square_aoi_area():
    aoi = square_aoi(76.6, 25.0, 4.5)
    assert abs(aoi["area_ha"].iloc[0] - 2025) < 1


def test_preprocess_modes_keep_shape_and_dtype():
    img = (np.random.default_rng(0).random((64, 64, 3)) * 200).astype(np.uint8)
    for mode in ("none", "percentile", "clahe"):
        out = preprocess(img, mode)
        assert out.shape == img.shape and out.dtype == np.uint8
    assert percentile_stretch(img).max() == 255


def test_clean_fields_filters_slivers_and_small():
    aoi = square_aoi(76.6, 25.0, 1.0)
    utm = aoi.to_crs(32643)
    x0, y0, _, _ = utm.total_bounds
    geoms = [
        box(x0 + 100, y0 + 100, x0 + 200, y0 + 200),  # 1 ha square -> kept
        box(x0 + 300, y0 + 100, x0 + 310, y0 + 110),  # 100 m2 -> too small
        box(x0 + 100, y0 + 400, x0 + 900, y0 + 404),  # road-like strip -> low compactness
    ]
    raw = gpd.GeoDataFrame({"seg_confidence": [0.9, 0.8, 0.7]}, geometry=geoms, crs=32643)
    out = clean_fields(raw, aoi, load_config().segmentation)
    assert len(out) == 1
    assert abs(out["area_ha"].iloc[0] - 1.0) < 0.05
