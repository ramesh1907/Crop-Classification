"""XGBoost training with spatially grouped cross-validation.

* **Spatial CV** - fields are grouped into ~5 km blocks and whole blocks are held
  out (``StratifiedGroupKFold``). Neighbouring fields share soil, sowing dates
  and imagery artefacts; random splits would overstate accuracy.
* **Early stopping** uses an inner, also block-grouped, validation split carved
  from each training fold - the test fold is never seen during fitting.
* **Class imbalance** - sample weights ``(n / n_c) ** 0.5`` (``balanced_sqrt``).
* The final model is refit on all data with the median best iteration.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from cropclass.config import Config
from cropclass.modeling.dataset import TrainingSet
from cropclass.utils.logging import get_logger

log = get_logger(__name__)


def _device() -> str:
    try:
        XGBClassifier(n_estimators=1, device="cuda").fit(np.zeros((4, 1)), [0, 1, 0, 1])
        return "cuda"
    except Exception:
        return "cpu"


def sample_weights(y: np.ndarray, scheme: str) -> np.ndarray:
    if scheme == "none":
        return np.ones(len(y))
    counts = np.bincount(y)
    w = len(y) / (len(counts) * counts)
    if scheme == "balanced_sqrt":
        w = np.sqrt(w)
    return w[y]


def _model(params: dict, n_classes: int, seed: int, device: str, **override) -> XGBClassifier:
    p = {**params, **override}
    return XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
        random_state=seed,
        n_jobs=-1,
        device=device,
        **p,
    )


def cross_validate(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: pd.Series,
    cfg: Config,
    device: str = "cpu",
    params: dict | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Out-of-fold class probabilities and best iterations per fold."""
    mc, seed = cfg.model, cfg.project.random_seed
    params = dict(params or mc.params)
    n_classes = int(y.max()) + 1
    oof = np.zeros((len(y), n_classes), dtype=np.float32)
    best_iters: list[int] = []
    outer = StratifiedGroupKFold(n_splits=mc.cv_folds, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(outer.split(X, y, groups)):
        inner = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed + fold)
        fit_idx, val_idx = next(inner.split(X.iloc[tr], y[tr], groups.iloc[tr]))
        fit_idx, val_idx = tr[fit_idx], tr[val_idx]
        m = _model(params, n_classes, seed, device)
        m.fit(
            X.iloc[fit_idx], y[fit_idx],
            sample_weight=sample_weights(y[fit_idx], mc.class_weighting),
            eval_set=[(X.iloc[val_idx], y[val_idx])],
            verbose=False,
        )
        oof[te] = m.predict_proba(X.iloc[te])
        best_iters.append(int(m.best_iteration) + 1)
        log.info(
            f"  fold {fold + 1}/{mc.cv_folds}: n_test={len(te):5d}  "
            f"acc={accuracy_score(y[te], oof[te].argmax(1)):.3f}  "
            f"macroF1={f1_score(y[te], oof[te].argmax(1), average='macro'):.3f}  best_iter={best_iters[-1]}"
        )
    return oof, best_iters


def metrics_dict(y: np.ndarray, pred: np.ndarray, classes: list[str]) -> dict:
    return {
        "overall_accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
        "cohen_kappa": float(cohen_kappa_score(y, pred)),
        "per_class": classification_report(
            y, pred, labels=range(len(classes)), target_names=classes, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y, pred, labels=range(len(classes))).tolist(),
    }


def state_of(lon: float, lat: float) -> str:
    """Coarse state assignment for the four AgriFieldNet survey regions."""
    if lon < 78.5:
        return "Rajasthan"
    if lat < 22:
        return "Odisha"
    if lon > 85.5:
        return "Bihar"
    return "Uttar Pradesh"


def shap_importance(model: XGBClassifier, X: pd.DataFrame, max_rows: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Mean |SHAP| per feature and class (TreeSHAP via ``pred_contribs``)."""
    import xgboost as xgb

    Xs = X.sample(min(len(X), max_rows), random_state=seed)
    contribs = model.get_booster().predict(xgb.DMatrix(Xs), pred_contribs=True)  # (n, classes, f+1)
    contribs = np.abs(contribs[..., :-1]).mean(axis=0)  # (classes, f)
    return pd.DataFrame(contribs.T, index=X.columns)


ABLATIONS = {
    "Single date (Feb) S2 bands": lambda c: c.str.match(r"^B\w+_p05_mean$"),
    "S2 bands time series": lambda c: c.str.match(r"^B\w+_p\d\d_mean$"),
    "S2 bands + indices (mean)": lambda c: c.str.match(r"^[A-Za-z0-9]+_p\d\d_mean$") & ~c.str.match(r"^(VV|VH|VHVV)_"),
    "S2 bands + indices (mean + median)": lambda c: c.str.match(r"^[A-Za-z0-9]+_p\d\d_(mean|median)$") & ~c.str.match(r"^(VV|VH|VHVV)_"),
    "+ Sentinel-1 radar": lambda c: c.str.match(r"^[A-Za-z0-9]+_p\d\d_(mean|median)$"),
    "+ phenology metrics (full model)": lambda c: np.ones(len(c), dtype=bool),
}


def ablation_study(ts: TrainingSet, y: np.ndarray, cfg: Config, device: str) -> pd.DataFrame:
    """Contribution of each feature family, measured with the same spatial CV."""
    rows = []
    fast = {**cfg.model.params, "n_estimators": 600, "learning_rate": 0.08}
    for name, selector in ABLATIONS.items():
        cols = ts.X.columns[np.asarray(selector(ts.X.columns))]
        oof, _ = cross_validate(ts.X[cols], y, ts.groups, cfg, device, params=fast)
        pred = oof.argmax(1)
        rows.append(
            {
                "feature_set": name,
                "n_features": len(cols),
                "overall_accuracy": accuracy_score(y, pred),
                "macro_f1": f1_score(y, pred, average="macro"),
                "kappa": cohen_kappa_score(y, pred),
            }
        )
        log.info(f"ablation | {name:38s} | {len(cols):4d} feats | macroF1={rows[-1]['macro_f1']:.3f}")
    return pd.DataFrame(rows)


def train_and_evaluate(ts: TrainingSet, cfg: Config, model_dir: Path, metrics_dir: Path, ablation: bool = True) -> dict:
    model_dir, metrics_dir = Path(model_dir), Path(metrics_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    device = _device()
    log.info(f"XGBoost device: [bold]{device}[/bold]")

    le = LabelEncoder().fit(ts.y)
    classes = list(le.classes_)
    y = le.transform(ts.y)

    log.info(f"Spatial {cfg.model.cv_folds}-fold CV on {len(y):,} fields / {ts.groups.nunique()} blocks")
    oof, best_iters = cross_validate(ts.X, y, ts.groups, cfg, device)
    pred = oof.argmax(1)
    report = metrics_dict(y, pred, classes)
    report["classes"] = classes
    report["n_samples"] = int(len(y))
    report["n_features"] = int(ts.X.shape[1])
    report["n_spatial_blocks"] = int(ts.groups.nunique())
    report["best_iterations"] = best_iters

    # Per-state accuracy (AOI is in Rajasthan).
    c = ts.meta.geometry.representative_point()
    states = np.array([state_of(x, yy) for x, yy in zip(c.x, c.y)])
    report["per_state"] = {
        s: {
            "n": int((states == s).sum()),
            "overall_accuracy": float(accuracy_score(y[states == s], pred[states == s])),
            "macro_f1": float(f1_score(y[states == s], pred[states == s], average="macro")),
        }
        for s in sorted(set(states))
    }

    oof_df = pd.DataFrame(oof, columns=[f"p_{k}" for k in classes], index=ts.X.index)
    oof_df.insert(0, "true", ts.y.values)
    oof_df.insert(1, "pred", le.inverse_transform(pred))
    oof_df.insert(2, "state", states)
    oof_df.insert(3, "block", ts.groups.values)
    oof_df.to_csv(metrics_dir / "oof_predictions.csv")

    # Final model on all samples.
    n_final = int(np.median(best_iters) * 1.1)
    params = {k: v for k, v in cfg.model.params.items() if k != "early_stopping_rounds"}
    final = _model(params, len(classes), cfg.project.random_seed, device, n_estimators=n_final)
    final.fit(ts.X, y, sample_weight=sample_weights(y, cfg.model.class_weighting), verbose=False)
    final.save_model(model_dir / "xgb_model.json")
    (model_dir / "model_meta.json").write_text(
        json.dumps(
            {"classes": classes, "features": list(ts.X.columns), "n_estimators": n_final, "season": cfg.season.name},
            indent=2,
        )
    )

    gain = pd.Series(final.get_booster().get_score(importance_type="gain")).reindex(ts.X.columns).fillna(0)
    shap = shap_importance(final, ts.X, seed=cfg.project.random_seed)
    shap.columns = classes
    imp = pd.DataFrame({"gain": gain, "mean_abs_shap": shap.mean(axis=1)}).join(shap)
    imp.sort_values("mean_abs_shap", ascending=False).to_csv(metrics_dir / "feature_importance.csv")

    if ablation:
        ablation_study(ts, y, cfg, device).to_csv(metrics_dir / "ablation.csv", index=False)

    (metrics_dir / "cv_metrics.json").write_text(json.dumps(report, indent=2))
    log.info(
        f"[bold green]Spatial CV[/bold green]  OA={report['overall_accuracy']:.3f}  "
        f"macroF1={report['macro_f1']:.3f}  kappa={report['cohen_kappa']:.3f}"
    )
    return report
