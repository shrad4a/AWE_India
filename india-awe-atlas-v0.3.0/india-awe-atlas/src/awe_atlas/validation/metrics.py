"""Validation metrics with sample counts and dependence-aware confidence intervals.

Confidence intervals use a MOVING-BLOCK BOOTSTRAP over whole days of soundings (not individual levels),
because levels within a sounding and consecutive soundings are correlated. Pooled point estimates are
reported only alongside station-level and stratified results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from awe_atlas.validation.circular_statistics import direction_error_metrics


def scalar_metrics(model, obs) -> dict:
    m = np.asarray(model, dtype=float)
    o = np.asarray(obs, dtype=float)
    ok = np.isfinite(m) & np.isfinite(o)
    n_missing = int((~ok).sum())
    m, o = m[ok], o[ok]
    n = int(m.size)
    if n == 0:
        return dict(n=0, n_missing=n_missing, mbe=np.nan, mae=np.nan, rmse=np.nan, sde=np.nan, r=np.nan, r2=np.nan)
    e = m - o
    r = float(stats.pearsonr(m, o)[0]) if n >= 3 and np.std(m) > 0 and np.std(o) > 0 else np.nan
    return dict(n=n, n_missing=n_missing, mbe=float(e.mean()), mae=float(np.abs(e).mean()),
                rmse=float(np.sqrt((e ** 2).mean())), sde=float(e.std(ddof=1)) if n > 1 else np.nan,
                r=r, r2=float(r ** 2) if np.isfinite(r) else np.nan, obs_mean=float(o.mean()), mod_mean=float(m.mean()))


def block_bootstrap_ci(pairs: pd.DataFrame, metric_fn, time_col: str = "obs_time", block_days: int = 10,
                       n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile CI from a moving-block bootstrap of consecutive days."""
    if pairs.empty:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    day = pd.to_datetime(pairs[time_col]).dt.floor("D")
    days = np.array(sorted(day.unique()))
    if len(days) < 2:
        return (np.nan, np.nan)
    groups = {d: idx for d, idx in pairs.groupby(day).indices.items()}
    L = max(1, min(block_days, len(days)))
    n_blocks = int(np.ceil(len(days) / L))
    vals = []
    for _ in range(n_boot):
        starts = rng.integers(0, len(days) - L + 1, n_blocks)
        sel = np.concatenate([groups[d] for s in starts for d in days[s:s + L] if d in groups])
        v = metric_fn(pairs.iloc[sel])
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < 20:
        return (np.nan, np.nan)
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))


def validate_pairs(pairs: pd.DataFrame, bootstrap: bool = True, n_boot: int = 500, block_days: int = 10, seed: int = 0) -> dict:
    if pairs.empty:
        return {"n": 0}
    res = {"speed": scalar_metrics(pairs.spd_mod, pairs.spd_obs),
           "u": scalar_metrics(pairs.u_mod, pairs.u_obs), "v": scalar_metrics(pairs.v_mod, pairs.v_obs),
           "direction": direction_error_metrics(pairs.dir_mod, pairs.dir_obs),
           "n_soundings": int(pairs["obs_time"].nunique())}
    if bootstrap:
        for name, fn in (("mbe", lambda p: float((p.spd_mod - p.spd_obs).mean())),
                         ("rmse", lambda p: float(np.sqrt(((p.spd_mod - p.spd_obs) ** 2).mean())))):
            res["speed"][f"{name}_ci95"] = block_bootstrap_ci(pairs, fn, n_boot=n_boot, block_days=block_days, seed=seed)
        res["ci_method"] = f"moving-block bootstrap over days (block={block_days} d, n={n_boot}), percentile 95 %"
    return res


def stratified(pairs: pd.DataFrame, by: str, bins=None, seasons=None, min_n: int = 30) -> pd.DataFrame:
    """Metrics by height bin ('height'), 'season', 'month' or 'hour'. Bins with n < min_n are flagged."""
    if pairs.empty:
        return pd.DataFrame()
    p = pairs.copy()
    if by == "height":
        bins = bins or [0, 100, 250, 500, 750, 1000, 1500, 2000, 3000]
        p["group"] = pd.cut(p.height_agl_m, bins=bins)
    elif by == "season":
        from awe_atlas.atmospheric.wind_profiles import IMD_SEASONS, season_of
        p["group"] = season_of(pd.to_datetime(p.obs_time).dt.month, seasons or IMD_SEASONS)
    elif by == "month":
        p["group"] = pd.to_datetime(p.obs_time).dt.month
    elif by == "hour":
        p["group"] = pd.to_datetime(p.obs_time).dt.hour
    else:
        raise ValueError(by)
    rows = []
    for g, d in p.groupby("group", observed=True):
        s = scalar_metrics(d.spd_mod, d.spd_obs)
        dm = direction_error_metrics(d.dir_mod, d.dir_obs)
        rows.append({"group": str(g), **{f"speed_{k}": v for k, v in s.items()},
                     "dir_mae_deg": dm["mae_deg"], "dir_bias_deg": dm["circ_bias_deg"],
                     "n_soundings": int(d.obs_time.nunique()), "low_sample": s["n"] < min_n})
    return pd.DataFrame(rows)
