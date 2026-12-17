"""Field boundary delineation from very-high-resolution RGB imagery.

Model: **Delineate Anything v2** (Lavreniuk et al., ECCV-W 2026), a
resolution-agnostic YOLO11 instance-segmentation model trained on FBIS-73M
(73 M field instances, 61 countries, 0.25-10 m imagery). Weights: AGPL-3.0.

Inference strategy
------------------
1. Resample the VHR mosaic to ~3.6 m (area average) and apply CLAHE on the
   luminance channel. Empirically (Baran, Rajasthan): sub-metre input
   over-segments fields into crop rows/patches; a global percentile stretch
   breaks tiles containing bright villages; CLAHE at ~3.6 m recovers boundaries
   in hazy, low-contrast scenes and gave the most complete parcel map.
2. Slide a ``tile_size`` window with ``overlap`` (default 50 %).
3. Keep only instances whose mask centroid falls in the tile's *core*
   (the central ``step x step`` area). With 50 % overlap the cores tile the
   image exactly, so each field is predicted by the window that sees it with
   the most context - no duplicates, no tile-edge fragments.
4. Paint accepted masks (highest confidence first) into a label raster and
   polygonise it -> non-overlapping field polygons.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import shapes
from shapely.geometry import shape
from tqdm import tqdm

from cropclass.config import SegmentationCfg
from cropclass.data.aoi import utm_crs
from cropclass.utils.logging import get_logger
from cropclass.utils.net import download_many

log = get_logger(__name__)


def percentile_stretch(img: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    """Per-band linear stretch to uint8 (``img``: H x W x C)."""
    out = np.empty(img.shape, dtype=np.uint8)
    for c in range(img.shape[2]):
        band = img[..., c].astype(np.float32)
        valid = band[band > 0]
        a, b = np.percentile(valid if valid.size else band, [lo, hi])
        out[..., c] = np.clip((band - a) / max(b - a, 1e-6) * 255, 0, 255).astype(np.uint8)
    return out


def clahe(img: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    """Contrast-limited adaptive histogram equalisation on the L channel (Lab)."""
    import cv2

    lab = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def preprocess(rgb: np.ndarray, method: str) -> np.ndarray:
    if method == "percentile":
        return percentile_stretch(rgb)
    if method == "clahe":
        return clahe(rgb.astype(np.uint8))
    return rgb.astype(np.uint8)


class FieldDelineator:
    def __init__(
        self,
        weights_url: str,
        weights_path: Path,
        conf: float = 0.15,
        iou: float = 0.5,
        device: str | None = None,
        channel_order: str = "rgb",
    ):
        import torch
        from ultralytics import YOLO

        weights_path = Path(weights_path)
        if not weights_path.exists():
            log.info("Downloading Delineate Anything v2 weights ...")
            download_many([(weights_url, weights_path)], workers=1, desc="weights")
        self.model = YOLO(str(weights_path))
        self.conf, self.iou = conf, iou
        self.channel_order = channel_order.lower()
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        log.info(f"Delineate Anything v2 loaded on [bold]{self.device}[/bold]")

    def delineate(
        self,
        raster: Path,
        tile_size: int = 512,
        overlap: float = 0.5,
        batch: int = 8,
        input_resolution_m: float | None = None,
        preprocessing: str = "none",
    ) -> gpd.GeoDataFrame:
        """Delineate fields in an RGB GeoTIFF.

        ``input_resolution_m`` resamples the image (area average) before inference.
        Sub-metre imagery over-segments smallholder fields into crop rows and
        patches; ~2 m gives each 512 px tile enough context (~1 km) per window.
        """
        with rasterio.open(raster) as src:
            factor = 1
            if input_resolution_m:
                factor = max(1, int(round(input_resolution_m / abs(src.res[0]))))
            out_shape = (3, src.height // factor, src.width // factor)
            rgb = src.read([1, 2, 3], out_shape=out_shape, resampling=Resampling.average).transpose(1, 2, 0)
            transform = src.transform * src.transform.scale(src.width / out_shape[2], src.height / out_shape[1])
            crs = src.crs
        log.info(f"Delineation input: {rgb.shape[1]}x{rgb.shape[0]} px at {abs(transform.a):.2f} m (factor {factor})")
        img = preprocess(rgb, preprocessing)
        if self.channel_order == "bgr":
            img = img[..., ::-1]
        img = np.ascontiguousarray(img)
        H, W = img.shape[:2]
        step = int(tile_size * (1 - overlap))
        margin = (tile_size - step) // 2

        # Pad so that every core area is covered by a full window.
        pad = ((margin, tile_size + margin), (margin, tile_size + margin), (0, 0))
        padded = np.pad(img, pad, mode="reflect")
        origins = [(y, x) for y in range(0, H, step) for x in range(0, W, step)]

        labels = np.zeros((H, W), dtype=np.int32)
        scores: list[float] = []
        next_id = 1
        for i in tqdm(range(0, len(origins), batch), desc="delineate tiles", disable=None):
            chunk = origins[i : i + batch]
            # Ultralytics misreads strided views -> pass contiguous copies.
            tiles = [np.ascontiguousarray(padded[y : y + tile_size, x : x + tile_size]) for y, x in chunk]
            results = self.model.predict(
                tiles, imgsz=tile_size, conf=self.conf, iou=self.iou, retina_masks=True,
                max_det=1000, device=self.device, verbose=False,
            )
            for (y, x), res in zip(chunk, results):
                if res.masks is None:
                    continue
                masks = res.masks.data.cpu().numpy() > 0.5
                confs = res.boxes.conf.cpu().numpy()
                for k in np.argsort(-confs):
                    m = masks[k]
                    yy, xx = np.nonzero(m)
                    if yy.size < 16:
                        continue
                    cy, cx = yy.mean(), xx.mean()
                    if not (margin <= cy < margin + step and margin <= cx < margin + step):
                        continue  # centroid outside this tile's core
                    # Tile pixel (r, c) <-> image pixel (y + r - margin, x + c - margin)
                    gy, gx = yy + y - margin, xx + x - margin
                    ok = (gy >= 0) & (gy < H) & (gx >= 0) & (gx < W)
                    gy, gx = gy[ok], gx[ok]
                    free = labels[gy, gx] == 0
                    if free.sum() < 0.5 * gy.size:
                        continue  # mostly claimed by a more confident field
                    labels[gy[free], gx[free]] = next_id
                    scores.append(float(confs[k]))
                    next_id += 1

        log.info(f"{next_id - 1:,} field instances accepted - polygonising")
        polys, ids = [], []
        for geom, val in shapes(labels, mask=labels > 0, transform=transform, connectivity=4):
            polys.append(shape(geom))
            ids.append(int(val))
        gdf = gpd.GeoDataFrame({"instance": ids}, geometry=polys, crs=crs)
        gdf = gdf.dissolve(by="instance").reset_index()  # rare multi-part instances
        gdf["seg_confidence"] = [scores[i - 1] for i in gdf["instance"]]
        return gdf


def clean_fields(raw: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame, cfg: SegmentationCfg) -> gpd.GeoDataFrame:
    """Clip to AOI, regularise geometry, filter by size, assign ids and metrics."""
    c = aoi.to_crs(4326).geometry.iloc[0].centroid
    crs = utm_crs(c.x, c.y)
    g = raw.to_crs(crs)
    g = gpd.clip(g, aoi.to_crs(crs))
    g["geometry"] = g.geometry.buffer(1.5).buffer(-1.5)  # close 1-px slivers
    g["geometry"] = g.geometry.simplify(cfg.simplify_tolerance_m, preserve_topology=True)
    if cfg.inner_buffer_m:
        g["geometry"] = g.geometry.buffer(-cfg.inner_buffer_m)
    g = g.explode(index_parts=False)
    g = g[g.geometry.is_valid & ~g.geometry.is_empty]
    g["area_m2"] = g.geometry.area
    g["perimeter_m"] = g.geometry.length
    g["compactness"] = 4 * np.pi * g["area_m2"] / g["perimeter_m"] ** 2  # 1 = circle, ~0.785 = square
    g = g[
        (g["area_m2"] >= cfg.min_area_m2)
        & (g["area_m2"] <= cfg.max_area_m2)
        & (g["compactness"] >= cfg.min_compactness)  # drops roads, canals, slivers
    ].copy()
    g["area_ha"] = g["area_m2"] / 1e4
    g = g.sort_values(["area_m2"], ascending=False).reset_index(drop=True)
    g.insert(0, "field_id", np.arange(1, len(g) + 1))
    return g[["field_id", "area_ha", "perimeter_m", "compactness", "seg_confidence", "geometry"]].to_crs(4326)
