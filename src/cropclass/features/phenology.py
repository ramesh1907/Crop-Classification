"""Derived phenology metrics from the per-field monthly index series.

From each field's monthly NDVI (and NDYI / NDMI) curve we derive season-level
descriptors that are robust to small shifts in sowing date: peak value, peak
month, amplitude, green-up and senescence slopes and area under the curve.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

_COL = re.compile(r"^(?P<var>[A-Za-z0-9]+)_p(?P<p>\d{2})_(?P<stat>mean|median)$")


def series(df: pd.DataFrame, var: str, stat: str = "mean") -> pd.DataFrame:
    """Columns of one variable across periods, ordered by period."""
    cols = sorted(
        [c for c in df.columns if (m := _COL.match(c)) and m["var"] == var and m["stat"] == stat],
        key=lambda c: int(_COL.match(c)["p"]),
    )
    return df[cols]


def _interp_rows(a: np.ndarray) -> np.ndarray:
    """Linearly fill NaNs along each row (edge NaNs take the nearest value)."""
    out = a.copy()
    x = np.arange(a.shape[1])
    for i, row in enumerate(a):
        ok = np.isfinite(row)
        if ok.sum() >= 2:
            out[i] = np.interp(x, x[ok], row[ok])
        elif ok.sum() == 1:
            out[i] = row[ok][0]
    return out


def phenology_features(df: pd.DataFrame, stat: str = "mean") -> pd.DataFrame:
    feats = {}
    for var in ("NDVI", "NDYI", "NDMI", "NDRE"):
        s = series(df, var, stat)
        if s.empty:
            continue
        a = _interp_rows(s.to_numpy(dtype=float))
        valid = np.isfinite(a).all(axis=1)
        a_safe = np.where(np.isfinite(a), a, 0.0)
        peak_idx = np.argmax(a_safe, axis=1).astype(float)
        feats[f"{var}_max"] = np.nanmax(a, axis=1)
        feats[f"{var}_min"] = np.nanmin(a, axis=1)
        feats[f"{var}_amplitude"] = feats[f"{var}_max"] - feats[f"{var}_min"]
        feats[f"{var}_auc"] = np.nansum(a, axis=1)
        feats[f"{var}_std"] = np.nanstd(a, axis=1)
        feats[f"{var}_peak_period"] = np.where(valid, peak_idx + 1, np.nan)
        if var == "NDVI":
            d = np.diff(a, axis=1)
            feats["NDVI_greenup_slope"] = np.nanmax(d, axis=1)
            feats["NDVI_senescence_slope"] = np.nanmin(d, axis=1)
            feats["NDVI_valid_periods"] = np.isfinite(s.to_numpy(dtype=float)).sum(axis=1)
    return pd.DataFrame(feats, index=df.index).astype("float32")
