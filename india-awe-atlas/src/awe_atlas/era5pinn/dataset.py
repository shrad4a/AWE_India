"""ERA5 -> wind-profile training samples for the ERA5 PINN (experiment E2).

Files per year (data/raw/era5/<year>/):
  era5_pl_<year>.nc : z, q, t, u, v on pressure levels (valid_time, pressure_level, latitude, longitude)
  era5_sl_<year>.nc : u10, v10, u100, v100, sp, z (surface geopotential), blh, t2m, fsr
                      (required for the same year: it supplies the 100 m anchor wind and the BLH / stability /
                       roughness inputs)

Task: given the 100 m wind vector (anchor) and the local atmospheric state, predict the wind vector at any
height z (10–1500 m AGL), expressed in the frame of the 100 m wind:
    r_par(z)  = (U(z) . U100) / |U100|^2         (along-wind ratio; speed ratio when no veer)
    r_perp(z) = (U100 x U(z)) / |U100|^2         (cross-wind ratio; sign = turning direction)
So |r| = U(z)/U100 can be < 1 (negative shear, low-level jets above) — unlike a power law.

Heights AGL of pressure levels: h = (z_level - z_surface)/g0 (geopotential metres; differs from geometric
height by < 0.1 % below 2 km). Levels with p > surface pressure or h < 5 m are below ground and excluded.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from awe_atlas.utils.configuration import data_dir

G0 = 9.80665
KAPPA_EXP = 0.2857  # R/cp for potential temperature
FEATURES = ["lat", "lon", "elev_km", "log10_z0", "log_blh", "dthdz_Kkm", "sin_hour", "cos_hour", "sin_doy",
            "cos_doy", "log_U100"]


def year_files(year: str | int) -> tuple[Path, Path]:
    d = data_dir() / "raw" / "era5" / str(year)
    pl, sl = d / f"era5_pl_{year}.nc", d / f"era5_sl_{year}.nc"
    if not pl.exists():
        raise FileNotFoundError(f"missing {pl}")
    if not sl.exists():
        raise FileNotFoundError(f"missing {sl} (single-level file of the same year is needed for 100 m wind, BLH, t2m, roughness)")
    return pl, sl


def load_year(year) -> dict:
    """Read one year into float32 numpy arrays (about 0.7 GB in memory for the 2024 sample)."""
    import xarray as xr
    pl_path, sl_path = year_files(year)
    pl, sl = xr.open_dataset(pl_path), xr.open_dataset(sl_path)
    t = np.intersect1d(pl["valid_time"].values, sl["valid_time"].values)
    pl, sl = pl.sel(valid_time=t), sl.sel(valid_time=t)
    if not (np.allclose(pl.latitude, sl.latitude) and np.allclose(pl.longitude, sl.longitude)):
        raise ValueError("pressure-level and single-level grids differ")
    A = {"time": t, "lat": pl.latitude.values.astype("f8"), "lon": pl.longitude.values.astype("f8"),
         "plev_hpa": pl.pressure_level.values.astype("f8")}
    for k in ("z", "t", "u", "v"):
        A[k] = pl[k].transpose("valid_time", "pressure_level", "latitude", "longitude").values.astype("f4")
    for k in ("u10", "v10", "u100", "v100", "sp", "blh", "t2m", "fsr"):
        A[k] = sl[k].transpose("valid_time", "latitude", "longitude").values.astype("f4")
    A["zs"] = sl["z"].transpose("valid_time", "latitude", "longitude").values.astype("f4")
    return A


def build_samples(A: dict, n_profiles: int = 60000, seed: int = 0, hmax: float = 1000.0, min_u100: float = 3.0) -> dict:
    """Random (time, lat, lon) profiles -> per-profile features and per-(profile, height) targets."""
    rng = np.random.default_rng(seed)
    nt, nl, ny, nx = A["u"].shape
    it = rng.integers(0, nt, n_profiles)
    iy = rng.integers(0, ny, n_profiles)
    ix = rng.integers(0, nx, n_profiles)
    sel = lambda k: A[k][it, iy, ix].astype("f8")  # noqa: E731
    u100, v100 = sel("u100"), sel("v100")
    s100 = np.hypot(u100, v100)
    zs = sel("zs")
    sp, t2m, blh, fsr = sel("sp"), sel("t2m"), sel("blh"), sel("fsr")
    lat, lon = A["lat"][iy], A["lon"][ix]
    plev = A["plev_hpa"]
    zl = A["z"][it, :, iy, ix].astype("f8")            # (n, nl)
    h = (zl - zs[:, None]) / G0
    T = A["t"][it, :, iy, ix].astype("f8")
    U = A["u"][it, :, iy, ix].astype("f8")
    V = A["v"][it, :, iy, ix].astype("f8")
    valid = (h > 5) & (plev[None, :] * 100.0 < sp[:, None]) & (h <= hmax)
    # stability: potential-temperature gradient between 2 m and the valid level nearest 300 m AGL
    th2 = t2m * (100000.0 / sp) ** KAPPA_EXP
    thl = T * (1000.0 / plev[None, :]) ** KAPPA_EXP
    dist = np.where(valid, np.abs(h - 300.0), np.inf)
    j = np.argmin(dist, axis=1)
    rows_ = np.arange(n_profiles)
    has_ref = np.isfinite(dist[rows_, j])
    dthdz = np.where(has_ref, (thl[rows_, j] - th2) / np.maximum(h[rows_, j] - 2.0, 1.0) * 1000.0, np.nan)  # K/km
    times = A["time"][it].astype("datetime64[m]")
    hour_utc = (times - times.astype("datetime64[D]")).astype(int) / 60.0
    solar = (hour_utc + lon / 15.0) % 24.0
    doy = (times.astype("datetime64[D]") - times.astype("datetime64[Y]")).astype(int) + 1
    keep = (s100 >= min_u100) & has_ref & np.isfinite(blh) & (valid.sum(1) >= 2)
    F = np.column_stack([lat, lon, zs / G0 / 1000.0, np.log10(np.maximum(fsr, 1e-4)), np.log(np.maximum(blh, 20.0)),
                         dthdz, np.sin(2 * np.pi * solar / 24), np.cos(2 * np.pi * solar / 24),
                         np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25), np.log(s100)])
    # targets: pressure levels + 10 m, rotated into the 100 m-wind frame
    den = s100 ** 2
    def rot(uu, vv):
        return (uu * u100[:, None] + vv * v100[:, None]) / den[:, None], (u100[:, None] * vv - v100[:, None] * uu) / den[:, None]
    rp_l, rq_l = rot(U, V)
    rp_10, rq_10 = rot(sel("u10")[:, None], sel("v10")[:, None])
    H = np.concatenate([h, np.full((n_profiles, 1), 10.0)], axis=1)
    RP = np.concatenate([rp_l, rp_10], axis=1)
    RQ = np.concatenate([rq_l, rq_10], axis=1)
    VAL = np.concatenate([valid, np.ones((n_profiles, 1), bool)], axis=1) & keep[:, None]
    pi, li = np.nonzero(VAL)
    # negative-shear statistic (E2): profiles whose wind at some valid level in 150-500 m is below the 100 m wind
    spd_l = np.hypot(U, V)
    band = valid & (h >= 150) & (h <= 500)
    neg = np.any(band & (spd_l < s100[:, None]), axis=1)
    has_band = band.any(1) & keep
    day = times.astype("datetime64[D]").astype(int)
    tile = (np.floor(lat / 2.0) * 1000 + np.floor(lon / 2.0)).astype(int)
    return {"F": F, "feature_names": FEATURES, "keep": keep, "s100": s100, "day": day, "tile": tile,
            "lat": lat, "lon": lon, "blh": blh, "dthdz": dthdz, "fsr": fsr,
            "row_prof": pi, "row_h": H[pi, li], "row_rpar": RP[pi, li], "row_rperp": RQ[pi, li],
            "stats": {"profiles_sampled": int(n_profiles), "profiles_kept": int(keep.sum()),
                      "dropped_weak_100m_wind": int((s100 < min_u100).sum()),
                      "negative_shear_fraction_150_500m": float(neg[has_band].mean()) if has_band.any() else float("nan"),
                      "rows": int(len(pi))}}


def split(S: dict, test_frac: float = 0.2, val_frac: float = 0.15, seed: int = 0) -> dict:
    """Leakage-safe split: a profile is TEST only if both its 2x2 deg tile and its day are held out, TRAIN only
    if neither is; mixed profiles are discarded (they would share weather with both sides)."""
    rng = np.random.default_rng(seed)
    tiles, days = np.unique(S["tile"]), np.unique(S["day"])
    t_test = set(rng.choice(tiles, max(1, int(len(tiles) * test_frac)), replace=False))
    d_test = set(rng.choice(days, max(1, int(len(days) * test_frac)), replace=False))
    rest_t = [t for t in tiles if t not in t_test]
    rest_d = [d for d in days if d not in d_test]
    t_val = set(rng.choice(rest_t, max(1, int(len(tiles) * val_frac)), replace=False))
    d_val = set(rng.choice(rest_d, max(1, int(len(days) * val_frac)), replace=False))
    it_ = np.isin(S["tile"], list(t_test))
    id_ = np.isin(S["day"], list(d_test))
    iv_t = np.isin(S["tile"], list(t_val))
    iv_d = np.isin(S["day"], list(d_val))
    test = it_ & id_
    val = iv_t & iv_d & ~it_ & ~id_
    train = ~it_ & ~id_ & ~iv_t & ~iv_d
    k = S["keep"]
    return {"train": train & k, "val": val & k, "test": test & k}
