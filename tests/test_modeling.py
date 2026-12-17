import geopandas as gpd
import numpy as np
from shapely.geometry import Point

from cropclass.config import load_config
from cropclass.modeling.dataset import filter_fields, spatial_blocks
from cropclass.modeling.train import sample_weights, state_of
from cropclass.viz.figures import feature_family


def test_filter_fields_drops_rare_and_excluded():
    cfg = load_config(overrides={"training_data.min_samples_per_class": 3})
    crops = ["Wheat"] * 5 + ["Mustard"] * 3 + ["Potato"] * 2 + ["Berseem"] * 4
    g = gpd.GeoDataFrame({"crop": crops, "n_pixels": [10] * len(crops)},
                         geometry=[Point(i, 0) for i in range(len(crops))], crs=4326)
    out = filter_fields(g, cfg)
    assert set(out["label"]) == {"Wheat", "Mustard"}  # Potato rare, Berseem excluded


def test_spatial_blocks_group_neighbours():
    g = gpd.GeoDataFrame(geometry=[Point(76.601, 25.001), Point(76.602, 25.002), Point(77.5, 25.5)], crs=4326)
    b = spatial_blocks(g, 0.05)
    assert b.iloc[0] == b.iloc[1] != b.iloc[2]


def test_sample_weights_balanced_sqrt():
    y = np.array([0] * 90 + [1] * 10)
    w = sample_weights(y, "balanced_sqrt")
    assert w[y == 1][0] / w[y == 0][0] == np.sqrt(9)


def test_state_and_feature_family():
    assert state_of(76.6, 25.0) == "Rajasthan"
    assert state_of(84.0, 19.5) == "Odisha"
    assert feature_family("NDVI_p04_mean") == "Spectral index"
    assert feature_family("B8A_p02_median") == "S2 band"
    assert feature_family("VHVV_p01_mean") == "Sentinel-1 radar"
    assert feature_family("NDVI_greenup_slope") == "Phenology metric"
