"""Apply the trained XGBoost model to delineated fields."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from xgboost import XGBClassifier


def load_model(model_dir: Path) -> tuple[XGBClassifier, dict]:
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "model_meta.json").read_text())
    model = XGBClassifier()
    model.load_model(model_dir / "xgb_model.json")
    return model, meta


def predict_fields(fields: gpd.GeoDataFrame, features: pd.DataFrame, model_dir: Path) -> gpd.GeoDataFrame:
    """Return fields with ``crop``, ``confidence`` and per-class probabilities."""
    model, meta = load_model(model_dir)
    X = features.reindex(fields["field_id"].values)[meta["features"]]
    proba = model.predict_proba(X)
    classes = meta["classes"]
    out = fields.copy()
    out["crop"] = np.asarray(classes)[proba.argmax(1)]
    out["confidence"] = proba.max(1)
    top2 = np.sort(proba, axis=1)[:, -2]
    out["margin"] = out["confidence"] - top2  # best minus runner-up
    for i, c in enumerate(classes):
        out[f"p_{c.replace(' ', '_')}"] = proba[:, i].astype("float32")
    return out
