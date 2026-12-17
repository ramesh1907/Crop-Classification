"""Area-of-interest helpers."""

from __future__ import annotations

import geopandas as gpd
from shapely.geometry import Point


def utm_crs(lon: float, lat: float) -> str:
    return f"EPSG:{(32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1}"


def square_aoi(lon: float, lat: float, size_km: float, name: str = "AOI") -> gpd.GeoDataFrame:
    """A north-up square of side ``size_km`` centred on (lon, lat), in EPSG:4326."""
    crs = utm_crs(lon, lat)
    c = gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(crs).iloc[0]
    half = size_km * 500.0
    sq = c.buffer(half, cap_style="square")
    gdf = gpd.GeoDataFrame({"name": [name], "area_ha": [sq.area / 1e4]}, geometry=[sq], crs=crs)
    return gdf.to_crs(4326)
