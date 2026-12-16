"""Vertical coordinate reconstruction for ERA5 (model and pressure levels) and MERRA-2.

ERA5 model levels (L137, hybrid sigma-pressure; IFS documentation Part III):
    half-level pressure   p_{k+1/2} = a_{k+1/2} + b_{k+1/2} * p_s ,   k+1/2 = 0 (top) ... 137 (surface)
    full-level pressure   p_k = (p_{k-1/2} + p_{k+1/2}) / 2,           k = 1 (top) ... 137 (lowest)
Geopotential on full levels is integrated hydrostatically upward from the surface geopotential using
the IFS discretisation (identical to ECMWF's public ``compute_geopotential_on_ml.py``):
    dlnp_k   = ln(p_{k+1/2} / p_{k-1/2})                      (k = 1: ln(p_{3/2} / 0.1 Pa))
    alpha_k  = 1 - p_{k-1/2} / (p_{k+1/2} - p_{k-1/2}) * dlnp_k  (k = 1: ln 2)
    Phi_k    = Phi_{k+1/2} + Rd Tv_k alpha_k
    Phi_{k-1/2} = Phi_{k+1/2} + Rd Tv_k dlnp_k
Heights:
    geopotential height  H = Phi / g0
    geometric height     z = R_E H / (R_E - H)   (spherical Earth, constant-g0 geopotential definition;
                                                  differences from H are < 0.1 % below 3 km)
    height AGL            z_agl = z(Phi_k) - z(Phi_s)

The a/b coefficients are NOT embedded in this code. They must be supplied from an authoritative
source (ECMWF L137 table or the GRIB 'pv' key) and are validated on load.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from awe_atlas.utils.units import EARTH_RADIUS_M, EPS_VIRTUAL, G0, P0_STD, R_DRY


class CoefficientError(ValueError):
    pass


@dataclass
class HybridCoefficients:
    a_half: np.ndarray  # [Pa], length nlev+1, index 0 = model top
    b_half: np.ndarray  # [-],  length nlev+1
    source: str
    notes: list[str] = field(default_factory=list)

    @property
    def nlev(self) -> int:
        return len(self.a_half) - 1

    def half_pressure(self, ps):
        ps = np.asarray(ps, dtype=float)[..., None]
        return self.a_half + self.b_half * ps

    def full_pressure(self, ps):
        ph = self.half_pressure(ps)
        return 0.5 * (ph[..., :-1] + ph[..., 1:])


def validate_coefficients(a_half, b_half, expected_nlev: int | None = 137) -> list[str]:
    """Physical/structural checks. Raises CoefficientError on failure; returns informational notes."""
    a = np.asarray(a_half, dtype=float)
    b = np.asarray(b_half, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise CoefficientError("a and b must be 1-D arrays of equal length")
    if expected_nlev is not None and len(a) != expected_nlev + 1:
        raise CoefficientError(f"expected {expected_nlev + 1} half levels, got {len(a)}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise CoefficientError("non-finite coefficients")
    if abs(a[0]) > 1e-6 or abs(b[0]) > 1e-9:
        raise CoefficientError("model top must have a=0, b=0")
    if abs(b[-1] - 1.0) > 1e-9 or abs(a[-1]) > 1e-6:
        raise CoefficientError("surface half level must have a=0, b=1")
    if np.any(np.diff(b) < -1e-12) or np.any(b < 0) or np.any(b > 1):
        raise CoefficientError("b must be non-decreasing within [0, 1]")
    for ps in (50000.0, P0_STD, 105000.0):
        ph = a + b * ps
        if np.any(np.diff(ph) <= 0):
            raise CoefficientError(f"half-level pressure not strictly increasing downward at ps={ps} Pa")
    ph = a + b * P0_STD
    return [f"top full-level pressure at ps=101325 Pa: {0.5 * (ph[0] + ph[1]):.4f} Pa",
            f"lowest full-level pressure at ps=101325 Pa: {0.5 * (ph[-2] + ph[-1]):.2f} Pa"]


def load_l137_coefficients(path: str | Path) -> HybridCoefficients:
    """Load an a/b table as CSV with columns n, a, b (n = 0..137; a in Pa).

    The ECMWF L137 web table (columns n, a [Pa], b, ph [hPa], pf [hPa], ...) can be saved as CSV
    directly; extra columns are ignored.
    """
    df = pd.read_csv(path)
    cols = {c.strip().lower().split(" ")[0].split("[")[0]: c for c in df.columns}
    for need in ("n", "a", "b"):
        if need not in cols:
            raise CoefficientError(f"coefficient table missing column '{need}' (have {list(df.columns)})")
    df = df.sort_values(cols["n"])
    n = df[cols["n"]].to_numpy(int)
    if not np.array_equal(n, np.arange(len(n))):
        raise CoefficientError("column n must be 0..N contiguous")
    a = df[cols["a"]].to_numpy(float)
    b = df[cols["b"]].to_numpy(float)
    notes = validate_coefficients(a, b, expected_nlev=len(a) - 1)
    return HybridCoefficients(a, b, source=f"file:{Path(path).resolve()}", notes=notes)


def coefficients_from_pv(pv) -> HybridCoefficients:
    """GRIB 'pv' array = [a_0..a_N, b_0..b_N]."""
    pv = np.asarray(pv, dtype=float)
    if pv.size % 2:
        raise CoefficientError("pv must have even length")
    half = pv.size // 2
    a, b = pv[:half], pv[half:]
    notes = validate_coefficients(a, b, expected_nlev=half - 1)
    return HybridCoefficients(a, b, source="grib:pv", notes=notes)


def geopotential_on_model_levels(t, q, ps, phis, coeffs: HybridCoefficients, levels=None):
    """Hydrostatic geopotential on full model levels.

    Parameters
    ----------
    t, q : array (..., nlev_sel)   temperature [K], specific humidity [kg kg-1]; level axis LAST,
                                    ordered top -> bottom (ascending model-level number).
    ps   : array (...)              surface pressure [Pa]
    phis : array (...)              surface geopotential [m2 s-2]
    levels : sequence of int        model-level numbers of the level axis (1-based). Must be a
                                    contiguous block ending at the lowest level (nlev), because the
                                    integration starts at the surface. Default: all levels.
    Returns
    -------
    phi_full : (..., nlev_sel) geopotential [m2 s-2];  p_full : (..., nlev_sel) pressure [Pa]
    """
    t = np.asarray(t, dtype=float)
    q = np.asarray(q, dtype=float)
    ps = np.asarray(ps, dtype=float)
    phis = np.asarray(phis, dtype=float)
    nlev = coeffs.nlev
    if levels is None:
        levels = np.arange(1, nlev + 1)
    levels = np.asarray(levels, dtype=int)
    if t.shape[-1] != len(levels) or q.shape != t.shape:
        raise ValueError("t, q level axis must match 'levels'")
    if levels[-1] != nlev or np.any(np.diff(levels) != 1):
        raise ValueError("levels must be contiguous and end at the lowest model level "
                         f"({nlev}); hydrostatic integration starts at the surface")
    ph = coeffs.half_pressure(ps)  # (..., nlev+1)
    phi_full = np.empty_like(t)
    p_full = np.empty_like(t)
    z_h = phis.copy()
    tv_rd = R_DRY * t * (1.0 + EPS_VIRTUAL * q)
    for j in range(len(levels) - 1, -1, -1):
        lev = levels[j]
        p_up = ph[..., lev - 1]
        p_dn = ph[..., lev]
        if lev == 1:
            dlnp = np.log(p_dn / 0.1)
            alpha = np.log(2.0)
        else:
            dlnp = np.log(p_dn / p_up)
            alpha = 1.0 - (p_up / (p_dn - p_up)) * dlnp
        phi_full[..., j] = z_h + tv_rd[..., j] * alpha
        p_full[..., j] = 0.5 * (p_up + p_dn)
        z_h = z_h + tv_rd[..., j] * dlnp
    return phi_full, p_full


def geopotential_to_geometric_height(phi):
    """Geometric height above mean sea level [m] from geopotential [m2 s-2] (spherical Earth)."""
    h = np.asarray(phi, dtype=float) / G0
    return EARTH_RADIUS_M * h / (EARTH_RADIUS_M - h)


def height_agl_from_geopotential(phi, phis, geometric: bool = True):
    """Height above ground level [m]. geometric=False returns geopotential-height difference."""
    phi = np.asarray(phi, dtype=float)
    phis = np.asarray(phis, dtype=float)[..., None] if np.ndim(phis) == np.ndim(phi) - 1 else phis
    if geometric:
        return geopotential_to_geometric_height(phi) - geopotential_to_geometric_height(phis)
    return (phi - phis) / G0


def pressure_level_heights_agl(z_pl, phis, ps, p_levels_pa):
    """ERA5 pressure-level data: AGL height of each level and a below-ground mask.

    z_pl : (..., nlev) geopotential on pressure levels [m2 s-2]
    p_levels_pa : (nlev,) level pressures [Pa]
    Levels with p > p_s are below the model surface (ERA5 values there are extrapolated by the
    post-processing and must not be used as atmospheric data) -> flagged and set to NaN.
    """
    z_agl = height_agl_from_geopotential(z_pl, phis)
    below = np.asarray(p_levels_pa, dtype=float) > np.asarray(ps, dtype=float)[..., None]
    below |= z_agl <= 0
    return np.where(below, np.nan, z_agl), below


def merra2_heights_agl(h_mid_m, phis):
    """MERRA-2 M2I3NVASM: H (mid-layer height above sea level, m) and PHIS (m2 s-2) -> AGL [m].

    H in the GEOS output is derived from geopotential; treated here as geopotential height and
    converted to geometric height for consistency with the ERA5 pathway. lev=1 is the TOP layer.
    """
    h = np.asarray(h_mid_m, dtype=float)
    phi = h * G0
    return height_agl_from_geopotential(phi, phis, geometric=True)


@dataclass
class HeightCheck:
    ok: bool
    n_profiles: int
    n_non_monotonic: int
    n_nonpositive_lowest: int
    n_nan: int
    messages: list[str]


def check_heights(z_agl, top_to_bottom: bool = True, max_lowest_m: float = 100.0) -> HeightCheck:
    """Monotonicity and plausibility of reconstructed AGL heights (level axis last)."""
    z = np.asarray(z_agl, dtype=float)
    z2 = z.reshape(-1, z.shape[-1])
    if top_to_bottom:
        z2 = z2[:, ::-1]  # now bottom -> top
    finite = np.isfinite(z2)
    d = np.diff(z2, axis=1)
    nonmono = np.any((d <= 0) & finite[:, 1:] & finite[:, :-1], axis=1)
    first_valid = np.array([row[np.isfinite(row)][0] if np.isfinite(row).any() else np.nan for row in z2])
    nonpos = (first_valid <= 0) | (first_valid > max_lowest_m)
    msgs = []
    if nonmono.any():
        msgs.append(f"{int(nonmono.sum())} profiles have non-monotonic heights")
    if nonpos.any():
        msgs.append(f"{int(nonpos.sum())} profiles have implausible lowest-level height")
    nn = int((~finite).sum())
    if nn:
        msgs.append(f"{nn} NaN height values (below-ground or missing levels)")
    return HeightCheck(not (nonmono.any() or nonpos.any()), z2.shape[0], int(nonmono.sum()),
                       int(nonpos.sum()), nn, msgs)
