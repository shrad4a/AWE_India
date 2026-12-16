"""Baselines for bias correction / profile prediction with leakage-safe blocked evaluation.

Task (default): predict observed wind speed at matched (time, height) from reanalysis predictors.
Baseline 0 is the RAW reanalysis value (no model) — every learned model must beat it on held-out blocks.
Splits are grouped by contiguous time blocks (default calendar month) and optionally by station, so
adjacent time steps never sit on both sides of a split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def time_blocks(times, freq: str = "M") -> np.ndarray:
    t = pd.to_datetime(pd.Series(times))
    return t.dt.to_period(freq).astype(str).to_numpy()


def blocked_cv_evaluate(X: pd.DataFrame, y: np.ndarray, raw_baseline: np.ndarray, groups: np.ndarray,
                        models: dict | None = None, n_splits: int = 5, seed: int = 0) -> pd.DataFrame:
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import GroupKFold
    models = models or {"linear": LinearRegression(),
                        "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=seed, n_jobs=-1),
                        "gradient_boosting": GradientBoostingRegressor(random_state=seed)}
    y = np.asarray(y, float)
    raw = np.asarray(raw_baseline, float)
    n_groups = len(np.unique(groups))
    if n_groups < n_splits:
        raise ValueError(f"only {n_groups} independent blocks; need >= {n_splits} for blocked CV")
    rows = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups)):
        rows.append({"fold": k, "model": "raw_reanalysis", **_m(y[te], raw[te]), "n_test": len(te)})
        for name, mdl in models.items():
            mdl.fit(X.iloc[tr], y[tr])
            rows.append({"fold": k, "model": name, **_m(y[te], mdl.predict(X.iloc[te])), "n_test": len(te)})
    res = pd.DataFrame(rows)
    summary = res.groupby("model")[["rmse", "mae", "bias"]].agg(["mean", "std"])
    summary.attrs["note"] = "GroupKFold over time blocks; fold-to-fold spread shown as std"
    return summary


def _m(y, p):
    e = p - y
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e))}


def features_from_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    t = pd.to_datetime(pairs["obs_time"])
    return pd.DataFrame({"spd_mod": pairs["spd_mod"].to_numpy(), "u_mod": pairs["u_mod"].to_numpy(),
                         "v_mod": pairs["v_mod"].to_numpy(), "height_agl_m": pairs["height_agl_m"].to_numpy(),
                         "sin_doy": np.sin(2 * np.pi * t.dt.dayofyear / 365.25).to_numpy(),
                         "cos_doy": np.cos(2 * np.pi * t.dt.dayofyear / 365.25).to_numpy(),
                         "hour": t.dt.hour.to_numpy()})
