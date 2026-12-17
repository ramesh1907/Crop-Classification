"""Reference layers for maps (cached under ``data/external``)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import geopandas as gpd

from cropclass.utils.net import download_many

# India's boundary as officially depicted by India (Natural Earth "IND" point of view).
NE_INDIA_POV = "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries_ind.zip"
NE_ADMIN1 = "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_1_states_provinces.zip"


def _fetch(url: str, ext_dir: Path) -> Path:
    z = ext_dir / Path(url).name
    download_many([(url, z)], workers=1, desc=z.name)
    out = ext_dir / z.stem
    if not out.exists():
        with zipfile.ZipFile(z) as f:
            f.extractall(out)
    return next(out.glob("*.shp"))


def india_outline(ext_dir: Path) -> gpd.GeoDataFrame:
    shp = _fetch(NE_INDIA_POV, Path(ext_dir))
    world = gpd.read_file(shp)
    return world[world["ADM0_A3"] == "IND"][["geometry"]].to_crs(4326)


def india_states(ext_dir: Path) -> gpd.GeoDataFrame:
    shp = _fetch(NE_ADMIN1, Path(ext_dir))
    st = gpd.read_file(shp, columns=["adm0_a3", "name"])
    st = st[st["adm0_a3"] == "IND"].to_crs(4326)
    return gpd.clip(st, india_outline(ext_dir))
