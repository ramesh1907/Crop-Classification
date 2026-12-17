"""Publication-quality static figures (PNG, dark theme).

Every figure reads only cached pipeline outputs, so ``cropclass figures`` can be
re-run in seconds after any upstream step.
"""

from __future__ import annotations

import json
import re
from functools import cached_property
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

from cropclass.config import Config
from cropclass.imagery.earthengine import INDEX_EXPRESSIONS, season_periods
from cropclass.utils.logging import get_logger
from cropclass.viz import style as S

log = get_logger(__name__)
WEB_MERCATOR = 3857


# =============================================================== data access
class VizData:
    """Lazy loader for every artefact the figures need."""

    def __init__(self, cfg: Config, paths):
        self.cfg, self.p = cfg, paths

    @cached_property
    def months(self) -> list[str]:
        return [p.start.strftime("%b") for p in season_periods(self.cfg.season.start, self.cfg.season.end)]

    @cached_property
    def month_labels(self) -> list[str]:
        return [p.label for p in season_periods(self.cfg.season.start, self.cfg.season.end)]

    @cached_property
    def aoi(self) -> gpd.GeoDataFrame:
        return gpd.read_file(self.p.aoi)

    @cached_property
    def pred(self) -> gpd.GeoDataFrame:
        g = gpd.read_file(self.p.predictions)
        g["map_class"] = g["crop"].map(S.map_class)
        return g

    @cached_property
    def aoi_features(self) -> pd.DataFrame:
        return pd.read_parquet(self.p.aoi_features)

    @cached_property
    def labels(self) -> gpd.GeoDataFrame:
        return gpd.read_file(self.p.label_fields)

    @cached_property
    def train_features(self) -> pd.DataFrame:
        return pd.read_parquet(self.p.train_features)

    @cached_property
    def cv(self) -> dict:
        return json.loads((self.p.metrics / "cv_metrics.json").read_text())

    @cached_property
    def oof(self) -> pd.DataFrame:
        return pd.read_csv(self.p.metrics / "oof_predictions.csv", index_col=0)

    @cached_property
    def importance(self) -> pd.DataFrame:
        return pd.read_csv(self.p.metrics / "feature_importance.csv", index_col=0)

    @cached_property
    def ablation(self) -> pd.DataFrame:
        return pd.read_csv(self.p.metrics / "ablation.csv")

    @cached_property
    def area_summary(self) -> pd.DataFrame:
        g = self.pred
        t = g.groupby("map_class").agg(fields=("field_id", "size"), area_ha=("area_ha", "sum"))
        t = t.reindex([c for c in S.CROP_ORDER if c in t.index])
        t["share"] = t["area_ha"] / t["area_ha"].sum()
        return t

    @cached_property
    def aoi_lat(self) -> float:
        return float(self.aoi.geometry.iloc[0].centroid.y)

    def basemap(self, factor: int = 2) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        with rasterio.open(self.p.basemap) as r:
            img = r.read(out_shape=(3, r.height // factor, r.width // factor)).transpose(1, 2, 0)
            b = r.bounds
        return img, (b.left, b.right, b.bottom, b.top)

    def s2(self, tag: str) -> tuple[np.ndarray, rasterio.Affine, str]:
        f = next(self.p.s2_previews.glob(f"s2_{tag}_*.tif"))
        with rasterio.open(f) as r:
            return r.read(), r.transform, r.crs.to_string()


# =================================================================== helpers
def _aoi_extent(d: VizData, crs=WEB_MERCATOR, pad: float = 0.0) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = d.aoi.to_crs(crs).total_bounds
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    return x0 - dx, x1 + dx, y0 - dy, y1 + dy


def _frame(ax, extent) -> None:
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _scalebar(ax, lat: float, km: float = 1.0, mercator: bool = True, loc=(0.04, 0.05)) -> None:
    length = km * 1000 / (np.cos(np.radians(lat)) if mercator else 1.0)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    sx = x0 + (x1 - x0) * loc[0]
    sy = y0 + (y1 - y0) * loc[1]
    h = (y1 - y0) * 0.008
    ax.add_patch(Rectangle((sx - (x1 - x0) * 0.012, sy - (y1 - y0) * 0.02), length + (x1 - x0) * 0.024,
                           (y1 - y0) * 0.07, facecolor=S.SURFACE, alpha=0.72, edgecolor="none", zorder=20))
    ax.add_patch(Rectangle((sx, sy), length / 2, h, facecolor=S.TEXT, edgecolor="none", zorder=21))
    ax.add_patch(Rectangle((sx + length / 2, sy), length / 2, h, facecolor=S.TEXT_3, edgecolor="none", zorder=21))
    ax.text(sx, sy + h * 2.2, "0", color=S.TEXT_2, fontsize=8, ha="center", zorder=22)
    ax.text(sx + length, sy + h * 2.2, f"{km:g} km", color=S.TEXT, fontsize=8.5, ha="center", zorder=22)


def _north(ax, loc=(0.95, 0.9)) -> None:
    ax.annotate("", xy=(loc[0], loc[1] + 0.05), xytext=(loc[0], loc[1]), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.6", color=S.TEXT, lw=1.6), zorder=22)
    ax.text(loc[0], loc[1] - 0.025, "N", transform=ax.transAxes, color=S.TEXT, fontsize=10,
            ha="center", va="center", fontweight="bold", zorder=22)


def _pretty_feature(name: str, months: list[str]) -> str:
    m = re.match(r"^([A-Za-z0-9]+)_p(\d\d)_(mean|median)$", name)
    if m:
        var, p, stat = m.groups()
        var = {"VHVV": "VH/VV", "B8A": "B8A"}.get(var, var)
        return f"{var} · {months[int(p) - 1]} · {stat}"
    return name.replace("_", " ").replace("peak period", "peak month")


def feature_family(name: str) -> str:
    if re.match(r"^(VV|VH|VHVV)_p", name):
        return "Sentinel-1 radar"
    if re.match(r"^B\w*_p\d\d_", name):
        return "S2 band"
    if re.match(r"^[A-Za-z0-9]+_p\d\d_", name) and name.split("_")[0] in INDEX_EXPRESSIONS:
        return "Spectral index"
    return "Phenology metric"


def _hbar(ax, labels, values, colors, fmt="{:.2f}", xmax=None, label_size=10) -> None:
    """Thin horizontal bars, rounded data end, value at the tip (text in text ink)."""
    y = np.arange(len(values))[::-1]
    xmax = xmax or max(values) * 1.15
    ax.barh(y, values, height=0.58, color=colors, edgecolor="none", zorder=3)
    for yi, v in zip(y, values):
        ax.text(v + xmax * 0.012, yi, fmt.format(v), va="center", ha="left", fontsize=label_size, color=S.TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=label_size, color=S.TEXT)
    ax.set_xlim(0, xmax)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=S.GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)


# =================================================================== figures
def fig_study_area(d: VizData, out: Path) -> Path:
    from cropclass.viz.assets import india_outline, india_states

    ext = d.cfg.path("external", mkdir=False)
    ext.mkdir(parents=True, exist_ok=True)
    india, states = india_outline(ext), india_states(ext)
    labels = d.labels
    pts = labels.geometry.representative_point()
    from cropclass.modeling.train import state_of

    labels["state"] = [state_of(x, y) for x, y in zip(pts.x, pts.y)]

    fig = plt.figure(figsize=(16, 9))
    S.header(fig, "Study area & ground truth",
             f"{len(labels):,} surveyed fields in 4 states ({d.cv['n_samples']:,} after quality filtering) train the model · "
             f"the {d.cfg.aoi.size_km:g} km × {d.cfg.aoi.size_km:g} km mapping area lies in {d.cfg.aoi.name}")
    ax = fig.add_axes([0.03, 0.07, 0.46, 0.8])
    states.boundary.plot(ax=ax, color=S.AXIS, lw=0.5)
    india.boundary.plot(ax=ax, color=S.TEXT_2, lw=0.9)
    ax.scatter(pts.x, pts.y, s=3, color=S.ACCENT, alpha=0.55, lw=0, zorder=3)
    c = d.aoi.geometry.iloc[0].centroid
    ax.scatter([c.x], [c.y], s=260, marker="*", color=S.CROP_COLORS["Mustard"], edgecolor=S.SURFACE, lw=1.5, zorder=5)
    box = dict(boxstyle="round,pad=0.35", fc=S.SURFACE, ec="none", alpha=0.9)
    ax.annotate("Mapping area\nBaran, Rajasthan", (c.x, c.y), xytext=(c.x - 8.5, c.y - 6.0), color=S.TEXT, fontsize=11,
                arrowprops=dict(arrowstyle="-", color=S.TEXT_2, lw=0.8), zorder=6, bbox=box)
    for st, (dx, dy) in {"Rajasthan": (-7.0, 3.8), "Uttar Pradesh": (1.5, 4.0), "Bihar": (4.5, 3.5), "Odisha": (3.0, -2.6)}.items():
        sub = pts[labels["state"] == st]
        x, y = sub.x.median(), sub.y.median()
        ax.annotate(f"{st}\n{len(sub):,} fields", (x, y), xytext=(x + dx, y + dy), fontsize=10, color=S.TEXT_2,
                    arrowprops=dict(arrowstyle="-", color=S.TEXT_3, lw=0.7), bbox=box, zorder=6)
    ax.set_xlim(67.5, 98)
    ax.set_ylim(6.5, 37.5)
    ax.set_aspect(1 / np.cos(np.radians(22)))
    ax.axis("off")
    ax.text(0.0, -0.02, "India boundary as officially depicted by the Government of India (Natural Earth, IND view).",
            transform=ax.transAxes, fontsize=8, color=S.TEXT_3)

    # Crop composition of the ground truth
    ax2 = fig.add_axes([0.56, 0.52, 0.4, 0.33])
    vc = labels["crop"].value_counts()
    _hbar(ax2, [f"{k}" for k in vc.index], vc.values.astype(float), [S.ACCENT] * len(vc), fmt="{:,.0f}", label_size=9.5)
    ax2.set_title("Surveyed fields per crop (all states)", fontsize=12)
    ax2.tick_params(axis="x", labelsize=8.5)

    # AOI thumbnail
    ax3 = fig.add_axes([0.56, 0.07, 0.4, 0.36])
    img, ext3 = d.basemap(factor=4)
    ax3.imshow(img, extent=ext3)
    d.aoi.to_crs(WEB_MERCATOR).boundary.plot(ax=ax3, color=S.CROP_COLORS["Mustard"], lw=1.4)
    _frame(ax3, _aoi_extent(d, pad=0.03))
    ax3.set_title(f"Mapping area · {d.aoi['area_ha'].iloc[0]:,.0f} ha · VHR basemap", fontsize=12)
    _scalebar(ax3, d.aoi_lat, km=1)
    S.footer(fig, S.SOURCES)
    return S.save(fig, out, d.cfg.viz.dpi)


def fig_pipeline(d: VizData, out: Path) -> Path:
    cv = d.cv
    steps = [
        ("1", "Ground truth", f"{cv['n_samples']:,} surveyed fields\nAgriFieldNet India\n{len(cv['classes'])} crop classes"),
        ("2", "VHR basemap", f"{d.cfg.basemap.provider.title()} World Imagery\n~1.1 m · zoom {d.cfg.basemap.zoom}\n{d.aoi['area_ha'].iloc[0]:,.0f} ha AOI"),
        ("3", "Field boundaries", f"Delineate Anything v2\nYOLO11 instance seg.\n{len(d.pred):,} fields"),
        ("4", "Object features", f"Sentinel-2 + Sentinel-1\n{len(d.months)} monthly composites\nmean & median per field"),
        ("5", "XGBoost", f"{cv['n_features']} features\nspatial 5-fold CV\nOA {cv['overall_accuracy']:.2f} · κ {cv['cohen_kappa']:.2f}"),
        ("6", "Crop map", "crop type per field\n+ class probabilities\nGeoPackage / GeoJSON"),
    ]
    fig = plt.figure(figsize=(16, 5.6))
    S.header(fig, "From pixels to parcels: an object-based crop-mapping pipeline",
             "Classify each field as one object, using statistics of every pixel inside it, instead of labelling pixels one by one")
    n = len(steps)
    w, gap, x0, y0, h = 0.135, 0.025, 0.035, 0.18, 0.52
    for i, (num, title, body) in enumerate(steps):
        x = x0 + i * (w + gap)
        fig.add_artist(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, facecolor=S.SURFACE_2, edgecolor=S.GRID, lw=1))
        fig.text(x + 0.022, y0 + h - 0.08, num, ha="center", va="center", fontsize=12, fontweight="bold", color=S.SURFACE,
                 bbox=dict(boxstyle="circle,pad=0.35", fc=S.ACCENT if i not in (2, 4) else S.CROP_COLORS["Mustard"], ec="none"))
        fig.text(x + 0.012, y0 + h - 0.17, title, fontsize=15, fontweight="bold", color=S.TEXT, va="top")
        fig.text(x + 0.012, y0 + h - 0.27, body, fontsize=11.5, color=S.TEXT_2, va="top", linespacing=1.6)
        if i < n - 1:
            fig.add_artist(FancyArrowPatch((x + w + 0.003, y0 + h / 2), (x + w + gap - 0.003, y0 + h / 2),
                                           transform=fig.transFigure, arrowstyle="-|>,head_width=4,head_length=6",
                                           color=S.TEXT_3, lw=1.4))
    fig.text(0.035, 0.07, "Highlighted steps are the two models: a deep-learning boundary detector and a gradient-boosted crop classifier.",
             fontsize=9.5, color=S.TEXT_3)
    return S.save(fig, out, d.cfg.viz.dpi)


def fig_delineation(d: VizData, out: Path) -> Path:
    g = d.pred.to_crs(WEB_MERCATOR)
    img, ext = d.basemap(factor=2)
    full_img, _ = d.basemap(factor=1)
    fig = plt.figure(figsize=(16, 9.4))
    S.header(fig, "Field boundaries extracted from very-high-resolution imagery",
             f"{len(g):,} fields · {g['area_ha'].sum():,.0f} ha delineated ({g['area_ha'].sum() / d.aoi['area_ha'].iloc[0]:.0%} of the area) · "
             f"median field {g['area_ha'].median():.2f} ha · villages, roads and canals left out")
    ax = fig.add_axes([0.03, 0.06, 0.5, 0.82])
    ax.imshow(img, extent=ext)
    g.boundary.plot(ax=ax, color="#ffd54a", lw=0.45)
    _frame(ax, _aoi_extent(d))
    _scalebar(ax, d.aoi_lat, km=1)
    _north(ax)
    # zoom window
    x0, x1, y0, y1 = _aoi_extent(d)
    zx, zy, zw = x0 + (x1 - x0) * 0.55, y0 + (y1 - y0) * 0.12, (x1 - x0) * 0.22
    ax.add_patch(Rectangle((zx, zy), zw, zw, fill=False, edgecolor=S.TEXT, lw=1.4, zorder=10))
    ax.text(zx, zy + zw * 1.03, "zoom", color=S.TEXT, fontsize=9, va="bottom")

    with rasterio.open(d.p.basemap) as r:
        res = r.res[0]
        b = r.bounds
    c0, r0 = int((zx - b.left) / res), int((b.top - (zy + zw)) / res)
    n = int(zw / res)
    crop = full_img[r0 : r0 + n, c0 : c0 + n]
    zext = (zx, zx + zw, zy, zy + zw)
    for k, (title, overlay) in enumerate([("VHR basemap (input)", False), ("Delineate Anything v2 (output)", True)]):
        a = fig.add_axes([0.555 + k * 0.215, 0.43, 0.205, 0.45])
        a.imshow(crop, extent=zext)
        if overlay:
            g.cx[zext[0]:zext[1], zext[2]:zext[3]].boundary.plot(ax=a, color="#ffd54a", lw=0.9)
        _frame(a, zext)
        a.set_title(title, fontsize=11.5)
    a = fig.add_axes([0.6, 0.08, 0.37, 0.25])
    bins = np.arange(0, 4.01, 0.2)
    a.hist(g["area_ha"].clip(upper=4), bins=bins, color=S.ACCENT, edgecolor=S.SURFACE, lw=2, zorder=3)
    a.axvline(g["area_ha"].median(), color=S.TEXT_2, ls=(0, (6, 4)), lw=1.5, zorder=4)
    a.text(g["area_ha"].median() + 0.05, a.get_ylim()[1] * 0.9, f"median {g['area_ha'].median():.2f} ha", color=S.TEXT_2, fontsize=9.5)
    a.set_xlabel("Field size (ha, ≥4 ha grouped)")
    a.set_ylabel("Fields")
    a.yaxis.grid(True, color=S.GRID)
    a.set_axisbelow(True)
    a.set_title("Field size distribution", fontsize=12)
    S.footer(fig, "Basemap: Esri World Imagery (resampled to 3.6 m + CLAHE for inference) · Model: Delineate Anything v2, Lavreniuk et al. (AGPL-3.0)")
    return S.save(fig, out, d.cfg.viz.dpi)


def _crop_map_axes(ax, d: VizData, alpha: float = 0.88, basemap_factor: int = 2, dim: float = 0.55) -> None:
    img, ext = d.basemap(factor=basemap_factor)
    ax.imshow((img * dim).astype(np.uint8), extent=ext)
    g = d.pred.to_crs(WEB_MERCATOR)
    g.plot(ax=ax, color=[S.crop_color(c) for c in g["map_class"]], edgecolor=S.SURFACE, lw=0.35, alpha=alpha)
    _frame(ax, _aoi_extent(d))


def fig_crop_map(d: VizData, out: Path) -> Path:
    t = d.area_summary
    cv = d.cv
    raj = cv["per_state"].get("Rajasthan", {})
    fig = plt.figure(figsize=(16, 10))
    S.header(fig, f"Field-level crop map · {d.cfg.aoi.name} · {d.cfg.season.name}",
             f"{len(d.pred):,} fields classified by XGBoost on Sentinel-1/2 time series · {t['area_ha'].sum():,.0f} ha mapped")
    ax = fig.add_axes([0.03, 0.06, 0.56, 0.82])
    _crop_map_axes(ax, d)
    _scalebar(ax, d.aoi_lat, km=1)
    _north(ax)

    # Right panel: legend-as-chart (swatch · name · area bar · ha · share)
    x0 = 0.62
    fig.text(x0, 0.84, "Crop area", fontsize=15, fontweight="bold", color=S.TEXT)
    fig.text(x0, 0.81, "hectares and share of mapped cropland", fontsize=10.5, color=S.TEXT_2)
    max_ha = t["area_ha"].max()
    for i, (crop, row) in enumerate(t.iterrows()):
        y = 0.75 - i * 0.065
        fig.add_artist(FancyBboxPatch((x0, y - 0.012), 0.018, 0.03, boxstyle="round,pad=0,rounding_size=0.004",
                                      transform=fig.transFigure, color=S.crop_color(crop)))
        fig.text(x0 + 0.03, y + 0.003, crop, fontsize=12.5, color=S.TEXT, va="center")
        bw = 0.13 * row["area_ha"] / max_ha
        fig.add_artist(FancyBboxPatch((x0 + 0.115, y - 0.007), max(bw, 0.002), 0.02, boxstyle="round,pad=0,rounding_size=0.003",
                                      transform=fig.transFigure, color=S.crop_color(crop), alpha=0.9))
        fig.text(x0 + 0.115 + bw + 0.008, y + 0.003, f"{row['area_ha']:,.0f} ha", fontsize=11.5, color=S.TEXT, va="center")
        fig.text(0.965, y + 0.003, f"{row['share']:.0%}", fontsize=11.5, color=S.TEXT_2, va="center", ha="right")

    # KPI tiles
    kpis = [
        (f"{len(d.pred):,}", "fields mapped"),
        (f"{d.pred['confidence'].median():.2f}", "median confidence"),
        (f"{raj.get('overall_accuracy', cv['overall_accuracy']):.0%}", "accuracy, Rajasthan\n(spatial CV)"),
        (f"{cv['cohen_kappa']:.2f}", "Cohen's κ, all states\n(spatial CV)"),
    ]
    for i, (v, lab) in enumerate(kpis):
        xx = x0 + (i % 2) * 0.175
        yy = 0.2 - (i // 2) * 0.13
        fig.add_artist(FancyBboxPatch((xx, yy - 0.015), 0.16, 0.115, boxstyle="round,pad=0,rounding_size=0.008",
                                      transform=fig.transFigure, facecolor=S.SURFACE_2, edgecolor=S.GRID, lw=1))
        fig.text(xx + 0.012, yy + 0.06, v, fontsize=24, fontweight="bold", color=S.TEXT, va="center")
        fig.text(xx + 0.012, yy + 0.012, lab, fontsize=9.5, color=S.TEXT_2, va="center", linespacing=1.3)
    S.footer(fig, S.SOURCES)
    return S.save(fig, out, d.cfg.viz.dpi)


def fig_phenology(d: VizData, out: Path) -> Path:
    oof = d.oof
    raj = oof[oof["state"] == "Rajasthan"]
    X = d.train_features.reindex(raj.index)
    crops = [c for c in ["Mustard", "Wheat", "Gram", "Garlic", "Fallow"] if (raj["true"] == c).sum() >= 15]
    months = d.months
    x = np.arange(len(months))
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.6), sharex=True)
    fig.subplots_adjust(left=0.05, right=0.97, top=0.72, bottom=0.12, wspace=0.28)
    S.header(fig, "Why a time series: each crop has its own seasonal signature",
             "Median (line) and interquartile range (band) of surveyed fields in Rajasthan, rabi 2021-22 · "
             "Sentinel-2 monthly composites, field means")
    panels = [("NDVI", "Canopy greenness · NDVI (Sentinel-2)"), ("NDMI", "Canopy moisture · NDMI (Sentinel-2)"),
              ("VH", "Radar backscatter · VH dB (Sentinel-1)")]
    for ax, (var, title) in zip(axes, panels):
        cols = [f"{var}_p{i + 1:02d}_mean" for i in range(len(months))]
        ends = []
        for crop in crops:
            v = X.loc[raj["true"] == crop, cols].to_numpy(dtype=float)
            med = np.nanmedian(v, axis=0)
            q1, q3 = np.nanpercentile(v, 25, axis=0), np.nanpercentile(v, 75, axis=0)
            col = S.crop_color(crop)
            ax.fill_between(x, q1, q3, color=col, alpha=0.12, lw=0)
            ax.plot(x, med, color=col, lw=2.2, zorder=3)
            ax.scatter(x, med, s=34, color=col, edgecolor=S.SURFACE, lw=2, zorder=4)
            ends.append((med[-1], crop))
        ax.set_title(title, fontsize=12.5)
        ax.set_xticks(x)
        ax.set_xticklabels(months)
        ax.yaxis.grid(True, color=S.GRID)
        ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], color=S.crop_color(c), lw=2.5, marker="o", markersize=6, markeredgecolor=S.SURFACE) for c in crops]
    fig.legend(handles, [f"{c} (n={(raj['true'] == c).sum()})" for c in crops], loc="upper left", ncol=len(crops),
               bbox_to_anchor=(0.045, 0.86), fontsize=10.5, handlelength=1.6)
    ndvi = lambda crop, p: X.loc[raj["true"] == crop, f"NDVI_p{p:02d}_mean"].median()  # noqa: E731
    axes[0].annotate("Mustard: sown early,\ngreen by Dec, cut by Mar", xy=(2, ndvi("Mustard", 3)), xytext=(-0.1, 0.78),
                     color=S.TEXT_2, fontsize=9.5, arrowprops=dict(arrowstyle="-", color=S.TEXT_3, lw=0.8))
    axes[0].annotate("Wheat: peaks in Feb,\nstill green in Mar", xy=(5, ndvi("Wheat", 6)), xytext=(4.6, 0.72),
                     color=S.TEXT_2, fontsize=9.5, ha="left", arrowprops=dict(arrowstyle="-", color=S.TEXT_3, lw=0.8))
    S.footer(fig, S.SOURCES)
    return S.save(fig, out, d.cfg.viz.dpi)


def fig_confusion(d: VizData, out: Path) -> Path:
    cv = d.cv
    classes = cv["classes"]
    cm = np.array(cv["confusion_matrix"], dtype=float)
    support = cm.sum(1)
    order = np.argsort(-support)
    cm, classes, support = cm[order][:, order], [classes[i] for i in order], support[order]
    norm = cm / cm.sum(1, keepdims=True)
    fig = plt.figure(figsize=(12.5, 10.5))
    S.header(fig, "Confusion matrix · spatial 5-fold cross-validation",
             f"Row-normalised recall · {cv['n_samples']:,} fields, held out in ~5 km blocks · "
             f"OA {cv['overall_accuracy']:.1%} · macro-F1 {cv['macro_f1']:.2f} · κ {cv['cohen_kappa']:.2f}")
    ax = fig.add_axes([0.24, 0.1, 0.64, 0.74])
    im = ax.imshow(norm, cmap=S.SEQ_BLUE, vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            v = norm[i, j]
            if i == j or v >= 0.05:
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=10,
                        color="#0b0d10" if v > 0.55 else S.TEXT, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=35, ha="right", color=S.TEXT)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels([f"{c}  (n={int(n):,})" for c, n in zip(classes, support)], color=S.TEXT)
    ax.set_xlabel("Predicted crop")
    ax.set_ylabel("Surveyed crop", labelpad=12)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(classes)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(classes)), minor=True)
    ax.grid(which="minor", color=S.SURFACE, lw=2)
    ax.tick_params(which="both", length=0)
    cax = fig.add_axes([0.9, 0.1, 0.015, 0.74])
    cb = fig.colorbar(im, cax=cax, format=lambda v, _: f"{v:.0%}")
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=S.TEXT_2)
    return S.save(fig, out, d.cfg.viz.dpi)


def fig_class_metrics(d: VizData, out: Path) -> Path:
    cv = d.cv
    pc = {k: v for k, v in cv["per_class"].items() if k in cv["classes"]}
    df = pd.DataFrame(pc).T.sort_values("f1-score", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(left=0.13, right=0.97, top=0.8, bottom=0.16, wspace=0.35)
    S.header(fig, "How well each crop is recognised", "Spatial cross-validation, all four states · bars: F1-score per crop · right: accuracy per state")
    colors = [S.ACCENT] * len(df)  # one series -> one colour
    _hbar(axes[0], [f"{c}  (n={int(s):,})" for c, s in zip(df.index, df["support"])], df["f1-score"].values, colors, xmax=1.05)
    axes[0].set_title("F1-score per crop", fontsize=12.5)
    axes[0].set_xlabel("F1-score")
    st = pd.DataFrame(cv["per_state"]).T.sort_values("overall_accuracy", ascending=False)
    _hbar(axes[1], [f"{s}  (n={int(n):,})" for s, n in zip(st.index, st["n"])], st["overall_accuracy"].values,
          [S.ACCENT if s == "Rajasthan" else S.TEXT_3 for s in st.index], fmt="{:.0%}", xmax=1.1)
    axes[1].set_title("Overall accuracy per state", fontsize=12.5)
    axes[1].set_xlabel("Overall accuracy")
    fig.text(0.035, 0.03, "Rajasthan (highlighted) is where the mapping area lies. Odisha's high accuracy reflects a fallow-dominated class mix. Lentil (UP) is not separable at 10 m in mixed smallholdings - more labels needed.",
             fontsize=9.5, color=S.TEXT_3)
    return S.save(fig, out, d.cfg.viz.dpi)


def fig_feature_importance(d: VizData, out: Path) -> Path:
    imp = d.importance.copy()
    imp["family"] = [feature_family(f) for f in imp.index]
    top = imp.sort_values("mean_abs_shap", ascending=False).head(20)
    months = d.months
    fig = plt.figure(figsize=(16, 9))
    S.header(fig, "What the model looks at", "Mean |SHAP| contribution (TreeSHAP) of the final XGBoost model, averaged over all classes")
    ax = fig.add_axes([0.14, 0.1, 0.44, 0.75])
    _hbar(ax, [_pretty_feature(f, months) for f in top.index], top["mean_abs_shap"].values,
          [S.FAMILY_COLORS[f] for f in top["family"]], fmt="{:.3f}", label_size=9.5)
    ax.set_title("Top 20 features", fontsize=12.5)
    ax.legend(handles=[Patch(color=c, label=k) for k, c in S.FAMILY_COLORS.items()], loc="lower right", fontsize=9.5)

    # By month
    a2 = fig.add_axes([0.66, 0.55, 0.31, 0.3])
    per_month = []
    for i in range(len(months)):
        per_month.append(imp.loc[imp.index.str.contains(f"_p{i + 1:02d}_"), "mean_abs_shap"].sum())
    a2.bar(range(len(months)), per_month, width=0.6, color=S.ACCENT, zorder=3)
    a2.set_xticks(range(len(months)))
    a2.set_xticklabels(months)
    a2.yaxis.grid(True, color=S.GRID)
    a2.set_axisbelow(True)
    a2.set_title("Information by month", fontsize=12.5)
    a2.set_ylabel("Σ mean |SHAP|")
    # By variable
    a3 = fig.add_axes([0.73, 0.08, 0.24, 0.36])
    var = imp.index.str.extract(r"^([A-Za-z0-9]+)_p\d\d_")[0].values
    by_var = imp.assign(var=var).dropna(subset=["var"]).groupby("var")["mean_abs_shap"].sum().sort_values(ascending=False).head(8)
    _hbar(a3, [v.replace("VHVV", "VH/VV") for v in by_var.index], by_var.values,
          [S.FAMILY_COLORS[feature_family(f"{v}_p01_mean")] for v in by_var.index], fmt="{:.2f}", label_size=9.5)
    a3.set_title("Top variables (all months)", fontsize=12.5)
    return S.save(fig, out, d.cfg.viz.dpi)


def fig_ablation(d: VizData, out: Path) -> Path:
    ab = d.ablation
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4), sharey=True)
    fig.subplots_adjust(left=0.24, right=0.97, top=0.78, bottom=0.12, wspace=0.08)
    base, full = ab.iloc[0], ab.iloc[-1]
    S.header(fig, "Each feature family adds accuracy",
             f"Same spatial CV, growing feature sets · macro-F1 {base['macro_f1']:.2f} → {full['macro_f1']:.2f} "
             f"(+{(full['macro_f1'] / base['macro_f1'] - 1):.0%}) from a single image to the full object-based time series")
    labels = [f"{r.feature_set}  ({r.n_features})" for r in ab.itertuples()]
    cols = [S.TEXT_3] * (len(ab) - 1) + [S.ACCENT]
    _hbar(axes[0], labels, ab["overall_accuracy"].values, cols, fmt="{:.1%}", xmax=0.85)
    axes[0].set_title("Overall accuracy", fontsize=12.5)
    _hbar(axes[1], labels, ab["macro_f1"].values, cols, fmt="{:.3f}", xmax=0.62)
    axes[1].set_title("Macro-F1 (all crops weighted equally)", fontsize=12.5)
    return S.save(fig, out, d.cfg.viz.dpi)


def fig_ndvi_months(d: VizData, out: Path) -> Path:
    g = d.pred.to_crs(WEB_MERCATOR)
    feats = d.aoi_features.reindex(g["field_id"].values)
    months = d.month_labels
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.6))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.12, wspace=0.04, hspace=0.12)
    S.header(fig, "The season, field by field", "Mean NDVI of every delineated field per month (Sentinel-2) · last panel: resulting crop classes")
    norm = Normalize(0.1, 0.85)
    for i, ax in enumerate(axes.flat[:-1]):
        v = feats[f"NDVI_p{i + 1:02d}_mean"].values
        g.assign(v=v).plot(ax=ax, column="v", cmap=S.SEQ_GREEN, norm=norm, edgecolor=S.SURFACE, lw=0.2)
        _frame(ax, _aoi_extent(d))
        ax.set_title(months[i], fontsize=12)
    ax = axes.flat[-1]
    g.plot(ax=ax, color=[S.crop_color(c) for c in g["map_class"]], edgecolor=S.SURFACE, lw=0.2)
    _frame(ax, _aoi_extent(d))
    ax.set_title("Crop map", fontsize=12)
    cax = fig.add_axes([0.04, 0.065, 0.3, 0.018])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=S.SEQ_GREEN), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_label("NDVI (field mean)", color=S.TEXT_2)
    present = [c for c in S.CROP_ORDER if c in set(g["map_class"])]
    fig.legend(handles=[Patch(color=S.crop_color(c), label=c) for c in present], loc="lower right", ncol=len(present),
               bbox_to_anchor=(0.98, 0.03), fontsize=10)
    return S.save(fig, out, d.cfg.viz.dpi)


def fig_confidence(d: VizData, out: Path) -> Path:
    g = d.pred.to_crs(WEB_MERCATOR)
    img, ext = d.basemap(factor=2)
    fig = plt.figure(figsize=(16, 9))
    S.header(fig, "How sure is the model?", "Probability of the predicted crop for each field · low-confidence fields are candidates for field checks")
    ax = fig.add_axes([0.03, 0.06, 0.5, 0.8])
    ax.imshow((img * 0.4).astype(np.uint8), extent=ext)
    norm = Normalize(0.3, 1.0)
    g.plot(ax=ax, column="confidence", cmap=S.SEQ_CONF, norm=norm, edgecolor=S.SURFACE, lw=0.3)
    _frame(ax, _aoi_extent(d))
    _scalebar(ax, d.aoi_lat, km=1)
    cax = fig.add_axes([0.06, 0.035, 0.2, 0.015])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=S.SEQ_CONF), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=S.TEXT_2, labelsize=8.5)
    a = fig.add_axes([0.6, 0.12, 0.36, 0.68])
    present = [c for c in S.CROP_ORDER if c in set(g["map_class"]) and (g["map_class"] == c).sum() >= 10]
    data = [g.loc[g["map_class"] == c, "confidence"].values for c in present]
    parts = a.violinplot(data, vert=False, showmedians=False, showextrema=False, widths=0.75)
    for body, c in zip(parts["bodies"], present):
        body.set_facecolor(S.crop_color(c))
        body.set_alpha(0.55)
        body.set_edgecolor("none")
    meds = [np.median(x) for x in data]
    a.scatter(meds, range(1, len(present) + 1), s=60, color=S.TEXT, edgecolor=S.SURFACE, lw=2, zorder=3)
    for y, m in enumerate(meds, 1):
        a.text(m, y + 0.38, f"{m:.2f}", ha="center", fontsize=10, color=S.TEXT)
    a.set_yticks(range(1, len(present) + 1))
    a.set_yticklabels([f"{c}  ({(g['map_class'] == c).sum():,} fields)" for c in present], color=S.TEXT)
    a.set_xlim(0.2, 1.02)
    a.xaxis.grid(True, color=S.GRID)
    a.set_axisbelow(True)
    a.set_xlabel("Predicted-class probability")
    a.set_title("Confidence by predicted crop (dot = median)", fontsize=12.5)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    return S.save(fig, out, d.cfg.viz.dpi)


FIGURES = {
    "01_study_area": fig_study_area,
    "02_pipeline": fig_pipeline,
    "03_field_delineation": fig_delineation,
    "04_crop_map": fig_crop_map,
    "05_crop_phenology": fig_phenology,
    "06_confusion_matrix": fig_confusion,
    "07_class_and_state_accuracy": fig_class_metrics,
    "08_feature_importance": fig_feature_importance,
    "09_ablation": fig_ablation,
    "10_ndvi_season": fig_ndvi_months,
    "11_prediction_confidence": fig_confidence,
}


def make_all_figures(cfg: Config, paths, only: list[str] | None = None) -> list[Path]:
    S.apply_theme()
    d = VizData(cfg, paths)
    out = []
    for name, fn in FIGURES.items():
        if only and not any(o in name for o in only):
            continue
        p = fn(d, paths.figures / f"{name}.png")
        log.info(f"figure -> {p.name}")
        out.append(p)
    return out
