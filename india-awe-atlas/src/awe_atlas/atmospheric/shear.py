"""Vertical wind shear representations. No universal exponent is assumed anywhere.

Implemented (all documented in docs/methodology.md):
  * finite-difference shear dU/dz between adjacent levels [s-1]
  * layer power-law exponent alpha = ln(U2/U1) / ln(z2/z1) for a chosen layer (per time step)
  * least-squares power-law and log-law fits to a full profile, with goodness-of-fit, so that the
    representations can be compared rather than assumed.
"""
from __future__ import annotations

import numpy as np


def finite_difference_shear(speed, z):
    """dU/dz at layer mid-points. speed, z: (..., nlev) ordered bottom->top. Returns (shear, z_mid)."""
    s = np.asarray(speed, dtype=float)
    z = np.asarray(z, dtype=float)
    dz = np.diff(z, axis=-1)
    return np.diff(s, axis=-1) / np.where(dz == 0, np.nan, dz), 0.5 * (z[..., 1:] + z[..., :-1])


def power_law_exponent(u1, u2, z1, z2):
    """Layer exponent; NaN where either speed <= 0 (undefined)."""
    u1 = np.asarray(u1, dtype=float)
    u2 = np.asarray(u2, dtype=float)
    ok = (u1 > 0) & (u2 > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.log(u2 / u1) / np.log(np.asarray(z2, dtype=float) / np.asarray(z1, dtype=float))
    return np.where(ok, a, np.nan)


def fit_power_law(z, speed):
    """Fit U = U_ref (z / z_ref)^alpha with z_ref = lowest level. Returns dict(alpha, u_ref, r2, rmse)."""
    z = np.asarray(z, dtype=float)
    s = np.asarray(speed, dtype=float)
    m = np.isfinite(z) & np.isfinite(s) & (s > 0) & (z > 0)
    if m.sum() < 3:
        return dict(alpha=np.nan, u_ref=np.nan, z_ref=np.nan, r2=np.nan, rmse=np.nan, n=int(m.sum()))
    zr = z[m].min()
    x, y = np.log(z[m] / zr), np.log(s[m])
    A = np.vstack([x, np.ones_like(x)]).T
    (alpha, c), *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = np.exp(c) * (z[m] / zr) ** alpha
    return dict(alpha=float(alpha), u_ref=float(np.exp(c)), z_ref=float(zr),
                **_gof(s[m], pred), n=int(m.sum()))


def fit_log_law(z, speed):
    """Fit neutral log law U = (u*/k) ln(z / z0) by linear regression of U on ln z.

    The fitted z0 and u* are EFFECTIVE profile parameters, physically meaningful only within the
    surface layer under near-neutral stratification; above that they are curve-fit parameters.
    """
    k = 0.4
    z = np.asarray(z, dtype=float)
    s = np.asarray(speed, dtype=float)
    m = np.isfinite(z) & np.isfinite(s) & (z > 0)
    if m.sum() < 3:
        return dict(u_star=np.nan, z0=np.nan, r2=np.nan, rmse=np.nan, n=int(m.sum()))
    x = np.log(z[m])
    slope, icpt = np.polyfit(x, s[m], 1)
    if slope <= 0:
        return dict(u_star=np.nan, z0=np.nan, r2=np.nan, rmse=np.nan, n=int(m.sum()))
    pred = slope * x + icpt
    return dict(u_star=float(slope * k), z0=float(np.exp(-icpt / slope)), **_gof(s[m], pred), n=int(m.sum()))


def _gof(obs, pred):
    res = obs - pred
    sst = np.sum((obs - obs.mean()) ** 2)
    return dict(r2=float(1 - np.sum(res ** 2) / sst) if sst > 0 else np.nan,
                rmse=float(np.sqrt(np.mean(res ** 2))))


def compare_shear_models(z, speed):
    """Fit both representations to one (e.g. mean) profile and report fit statistics side by side."""
    return {"power_law": fit_power_law(z, speed), "log_law": fit_log_law(z, speed)}
