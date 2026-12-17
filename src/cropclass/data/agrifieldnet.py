"""AgriFieldNet India ground-truth crop labels.

Source: Radiant Earth Foundation & IDinsight (2022), *AgriFieldNet Competition
Dataset*, v1.0, https://doi.org/10.34911/rdnt.wu92p1 (CC-BY-4.0). Field-level crop
types surveyed on the ground in Uttar Pradesh, Rajasthan, Odisha and Bihar.

Each 256x256 px chip (10 m grid) ships two rasters:

* ``*_field_ids.tif`` - unique id per surveyed field (0 = not surveyed)
* ``*.tif``           - crop code per pixel

This module downloads the training chips, vectorises every field into a polygon,
dissolves fields that straddle chip borders and returns one row per field.
"""

from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape
from tqdm import tqdm

from cropclass.utils.logging import get_logger
from cropclass.utils.net import download_many, http_session

log = get_logger(__name__)

AZURE_CONTAINER = "https://radiantearth.blob.core.windows.net/mlhub"
DATASET_PREFIX = "ref_agrifieldnet_competition_v1"

# Official AgriFieldNet crop codes.
CROP_CODES: dict[int, str] = {
    1: "Wheat",
    2: "Mustard",
    3: "Lentil",
    4: "Fallow",
    5: "Green pea",
    6: "Sugarcane",
    8: "Garlic",
    9: "Maize",
    13: "Gram",
    14: "Coriander",
    15: "Potato",
    16: "Berseem",
    36: "Rice",
}


def list_label_blobs(split: str = "train") -> list[str]:
    """List blob names of the label chips via the Azure container listing API."""
    session = http_session()
    prefix = f"{DATASET_PREFIX}/{split}_labels/"
    names: list[str] = []
    marker = ""
    while True:
        params = {"restype": "container", "comp": "list", "prefix": prefix, "maxresults": 5000}
        if marker:
            params["marker"] = marker
        xml = session.get(AZURE_CONTAINER, params=params, timeout=60).text
        names += re.findall(r"<Name>([^<]+\.tif)</Name>", xml)
        nxt = re.search(r"<NextMarker>([^<]*)</NextMarker>", xml)
        marker = nxt.group(1) if nxt else ""
        if not marker:
            break
    return names


def download_labels(raw_dir: Path, split: str = "train", workers: int = 24) -> Path:
    """Download all label/field-id chips of ``split`` into ``raw_dir``."""
    out = Path(raw_dir) / f"{split}_labels"
    names = list_label_blobs(split)
    log.info(f"AgriFieldNet {split}: {len(names)} label rasters listed")
    jobs = [(f"{AZURE_CONTAINER}/{n}", out / Path(n).name) for n in names]
    download_many(jobs, workers=workers, desc=f"AgriFieldNet {split}")
    return out


def _chip_ids(label_dir: Path) -> list[str]:
    ids = set()
    for p in label_dir.glob("*_field_ids.tif"):
        ids.add(p.name.replace("_field_ids.tif", "").rsplit("_", 1)[-1])
    return sorted(ids)


def vectorize_fields(label_dir: Path, split: str = "train") -> gpd.GeoDataFrame:
    """Polygonise every surveyed field and attach its crop label.

    Returns a GeoDataFrame in EPSG:4326 with columns
    ``field_id, crop_id, crop, n_pixels, chip_id, utm_epsg, geometry``.
    """
    label_dir = Path(label_dir)
    records = []
    stem = f"{DATASET_PREFIX}_labels_{split}"
    for chip in tqdm(_chip_ids(label_dir), desc="vectorise chips", leave=False, disable=None):
        fid_path = label_dir / f"{stem}_{chip}_field_ids.tif"
        lab_path = label_dir / f"{stem}_{chip}.tif"
        with rasterio.open(fid_path) as src:
            fids = src.read(1).astype(np.int32)
            transform, crs = src.transform, src.crs
        crops = None
        if lab_path.exists():
            with rasterio.open(lab_path) as src:
                crops = src.read(1).astype(np.int32)
        mask = fids > 0
        if not mask.any():
            continue
        for geom, fid in shapes(fids, mask=mask, transform=transform, connectivity=4):
            fid = int(fid)
            pix = fids == fid
            crop_id = int(np.bincount(crops[pix]).argmax()) if crops is not None else 0
            records.append(
                {
                    "field_id": fid,
                    "crop_id": crop_id,
                    "chip_id": chip,
                    "utm_epsg": crs.to_epsg(),
                    "n_pixels": int(pix.sum()),
                    "geometry": shape(geom),
                }
            )
    if not records:
        raise RuntimeError(f"No fields found in {label_dir}")

    # Vectorise per UTM zone, then move everything to WGS84.
    parts = []
    df = pd.DataFrame.from_records(records)
    for epsg, sub in df.groupby("utm_epsg"):
        parts.append(gpd.GeoDataFrame(sub, geometry="geometry", crs=f"EPSG:{epsg}").to_crs(4326))
    gdf = pd.concat(parts, ignore_index=True)

    # A field can span several chips: dissolve by field id.
    gdf = gdf.dissolve(
        by="field_id",
        aggfunc={"crop_id": "first", "chip_id": "first", "utm_epsg": "first", "n_pixels": "sum"},
    ).reset_index()
    gdf["crop"] = gdf["crop_id"].map(CROP_CODES).fillna("Unknown")
    return gdf[["field_id", "crop_id", "crop", "n_pixels", "chip_id", "utm_epsg", "geometry"]]


def chip_footprints(label_dir: Path, split: str = "train") -> gpd.GeoDataFrame:
    """Footprint polygon of every chip (EPSG:4326) - useful for maps and spatial CV."""
    from shapely.geometry import box

    rows = []
    for p in Path(label_dir).glob("*_field_ids.tif"):
        chip = p.name.replace("_field_ids.tif", "").rsplit("_", 1)[-1]
        with rasterio.open(p) as src:
            g = gpd.GeoSeries([box(*src.bounds)], crs=src.crs).to_crs(4326).iloc[0]
        rows.append({"chip_id": chip, "geometry": g})
    return gpd.GeoDataFrame(rows, crs=4326)
