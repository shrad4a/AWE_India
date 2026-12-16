"""Circular statistics for wind direction (degrees).

References: Mardia & Jupp (2000) Directional Statistics; Fisher (1993) Statistical Analysis of
Circular Data. Direction errors are signed angular differences wrapped to [-180, 180).
"""
from __future__ import annotations

import numpy as np


def wrap_deg(d):
    """Wrap angles to [-180, 180)."""
    return (np.asarray(d, dtype=float) + 180.0) % 360.0 - 180.0


def angular_error(model_deg, obs_deg):
    """Signed error model - obs, wrapped to [-180, 180)."""
    return wrap_deg(np.asarray(model_deg, dtype=float) - np.asarray(obs_deg, dtype=float))


def circular_mean(deg, weights=None):
    d = np.radians(np.asarray(deg, dtype=float))
    m = np.isfinite(d)
    if not m.any():
        return np.nan
    w = np.ones_like(d) if weights is None else np.asarray(weights, dtype=float)
    s = np.sum(w[m] * np.sin(d[m]))
    c = np.sum(w[m] * np.cos(d[m]))
    return float(np.degrees(np.arctan2(s, c)) % 360.0)


def mean_resultant_length(deg):
    d = np.radians(np.asarray(deg, dtype=float))
    d = d[np.isfinite(d)]
    if d.size == 0:
        return np.nan
    return float(np.hypot(np.mean(np.sin(d)), np.mean(np.cos(d))))


def circular_std(deg):
    """Circular standard deviation sqrt(-2 ln R) [deg]."""
    r = mean_resultant_length(deg)
    if not np.isfinite(r) or r <= 0:
        return np.nan
    return float(np.degrees(np.sqrt(-2.0 * np.log(r))))


def direction_error_metrics(model_deg, obs_deg):
    """Signed circular bias, MAE and RMSE of wrapped errors, circular std of errors, n."""
    e = angular_error(model_deg, obs_deg)
    e = e[np.isfinite(e)]
    if e.size == 0:
        return dict(n=0, circ_bias_deg=np.nan, mae_deg=np.nan, rmse_deg=np.nan, circ_std_deg=np.nan)
    return dict(n=int(e.size), circ_bias_deg=float(wrap_deg(circular_mean(e))),
                mae_deg=float(np.mean(np.abs(e))), rmse_deg=float(np.sqrt(np.mean(e ** 2))),
                circ_std_deg=circular_std(e))


def circular_correlation(a_deg, b_deg):
    """Fisher & Lee (1983) / Jammalamadaka circular correlation coefficient."""
    a = np.radians(np.asarray(a_deg, dtype=float))
    b = np.radians(np.asarray(b_deg, dtype=float))
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return np.nan
    a, b = a[m], b[m]
    am = np.radians(circular_mean(np.degrees(a)))
    bm = np.radians(circular_mean(np.degrees(b)))
    sa, sb = np.sin(a - am), np.sin(b - bm)
    den = np.sqrt(np.sum(sa ** 2) * np.sum(sb ** 2))
    return float(np.sum(sa * sb) / den) if den > 0 else np.nan
