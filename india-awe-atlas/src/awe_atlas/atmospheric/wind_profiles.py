"""Harmonised profile tables, vertical interpolation (no silent extrapolation) and resource statistics.

Harmonised long-format schema (docs/data_dictionary.md):
    time_utc, lat, lon, source, level, vertical_coordinate, height_agl_m, pressure_pa, u_ms, v_ms,
    wind_speed_ms, wind_direction_deg, temperature_k, specific_humidity_kgkg, air_density_kgm3,
    qc_flag, processing
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from awe_atlas.atmospheric.wind_calculations import air_density, wind_direction_met, wind_speed

HARMONISED_COLUMNS = ["time_utc", "lat", "lon", "source", "level", "vertical_coordinate", "height_agl_m",
                      "pressure_pa", "u_ms", "v_ms", "wind_speed_ms", "wind_direction_deg", "temperature_k",
                      "specific_humidity_kgkg", "air_density_kgm3", "qc_flag", "processing"]

IMD_SEASONS = {"Winter": [1, 2], "Pre-monsoon": [3, 4, 5], "Monsoon": [6, 7, 8, 9], "Post-monsoon": [10, 11, 12]}


def build_harmonised_table(time_utc, lat, lon, source, level, vertical_coordinate, z_agl, u, v,
                           p=None, t=None, q=None, processing: str = "") -> pd.DataFrame:
    """Arrays (ntime, nlev) -> long table. Derived wind speed/direction/density are computed here."""
    time_utc = pd.DatetimeIndex(pd.to_datetime(time_utc, utc=True)).tz_convert("UTC").tz_localize(None)
    nt, nl = np.shape(u)
    tt = np.repeat(time_utc.to_numpy(), nl)
    lev = np.tile(np.asarray(level), nt)

    def flat(a):
        return np.full(nt * nl, np.nan) if a is None else np.broadcast_to(np.asarray(a, float), (nt, nl)).ravel()

    U, V = flat(u), flat(v)
    P, T, Q = flat(p), flat(t), flat(q)
    df = pd.DataFrame({
        "time_utc": tt, "lat": float(lat), "lon": float(lon), "source": source, "level": lev,
        "vertical_coordinate": vertical_coordinate, "height_agl_m": flat(z_agl), "pressure_pa": P,
        "u_ms": U, "v_ms": V, "wind_speed_ms": wind_speed(U, V), "wind_direction_deg": wind_direction_met(U, V),
        "temperature_k": T, "specific_humidity_kgkg": Q,
        "air_density_kgm3": air_density(P, T, np.nan_to_num(Q)) if p is not None and t is not None else np.nan,
        "qc_flag": 0, "processing": processing})
    return df


def interpolate_profile(z_src, values, z_target, allow_extrapolation: bool = False):
    """Interpolate one profile, linear in ln(z). Targets outside [min z, max z] -> NaN unless allowed.

    Returns (values_at_targets, extrapolated_mask). Extrapolation, when explicitly allowed, holds the
    nearest value constant and is flagged — it is never silent.
    """
    z = np.asarray(z_src, dtype=float)
    y = np.asarray(values, dtype=float)
    zt = np.asarray(z_target, dtype=float)
    m = np.isfinite(z) & np.isfinite(y) & (z > 0)
    out = np.full(zt.shape, np.nan)
    extrap = np.zeros(zt.shape, dtype=bool)
    if m.sum() < 2:
        return out, extrap
    order = np.argsort(z[m])
    zs, ys = z[m][order], y[m][order]
    inside = (zt >= zs[0]) & (zt <= zs[-1])
    out[inside] = np.interp(np.log(zt[inside]), np.log(zs), ys)
    if allow_extrapolation:
        lo, hi = zt < zs[0], zt > zs[-1]
        out[lo], out[hi] = ys[0], ys[-1]
        extrap = lo | hi
    return out, extrap


def profiles_to_heights(df: pd.DataFrame, heights, allow_extrapolation: bool = False) -> pd.DataFrame:
    """Harmonised long table -> long table at fixed AGL heights (u, v interpolated; speed recomputed
    from interpolated components). Adds column ``extrapolated``."""
    heights = np.asarray(heights, dtype=float)
    rows = []
    has_rho = "air_density_kgm3" in df and df["air_density_kgm3"].notna().any()
    for (t, src), g in df.groupby(["time_utc", "source"], sort=True):
        z = g["height_agl_m"].to_numpy(float)
        u, ex = interpolate_profile(z, g["u_ms"], heights, allow_extrapolation)
        v, _ = interpolate_profile(z, g["v_ms"], heights, allow_extrapolation)
        rho = interpolate_profile(z, g["air_density_kgm3"], heights, allow_extrapolation)[0] if has_rho \
            else np.full(heights.shape, np.nan)
        rows.append(pd.DataFrame({"time_utc": t, "source": src, "height_agl_m": heights, "u_ms": u, "v_ms": v,
                                  "air_density_kgm3": rho, "extrapolated": ex}))
    if not rows:
        return pd.DataFrame(columns=["time_utc", "source", "height_agl_m", "u_ms", "v_ms", "wind_speed_ms",
                                     "wind_direction_deg", "air_density_kgm3", "extrapolated"])
    out = pd.concat(rows, ignore_index=True)
    out["wind_speed_ms"] = wind_speed(out["u_ms"], out["v_ms"])
    out["wind_direction_deg"] = wind_direction_met(out["u_ms"], out["v_ms"])
    return out


def to_wide(df_heights: pd.DataFrame, value: str = "wind_speed_ms") -> pd.DataFrame:
    w = df_heights.pivot_table(index="time_utc", columns="height_agl_m", values=value, aggfunc="first", dropna=False)
    # keep heights without any data as all-NaN columns (reported, not hidden)
    return w.reindex(columns=sorted(df_heights["height_agl_m"].unique()))


# ------------------------------------------------------------------ resource statistics
def profile_summary(wide: pd.DataFrame) -> pd.DataFrame:
    """Per height: n, n_missing, mean, std, P10/P50/P90 of the time series (empirical percentiles)."""
    q = wide.quantile([0.1, 0.5, 0.9])
    return pd.DataFrame({"n": wide.notna().sum(), "n_missing": wide.isna().sum(), "mean": wide.mean(),
                         "std": wide.std(), "p10": q.loc[0.1], "p50": q.loc[0.5], "p90": q.loc[0.9]})


def season_of(month, seasons=IMD_SEASONS):
    lut = {m: s for s, ms in seasons.items() for m in ms}
    return pd.Series(month).map(lut).to_numpy()


def grouped_profiles(wide: pd.DataFrame, by: str, seasons=IMD_SEASONS, tz_offset_hours: float = 0.0):
    """Mean profile and sample count grouped by 'season', 'month', 'hour_utc', 'hour_local' or 'year'."""
    idx = pd.DatetimeIndex(wide.index)
    if by == "season":
        key = season_of(idx.month, seasons)
    elif by == "month":
        key = idx.month
    elif by == "hour_utc":
        key = idx.hour
    elif by == "hour_local":
        key = (idx + pd.Timedelta(hours=tz_offset_hours)).hour
    elif by == "year":
        key = idx.year
    else:
        raise ValueError(by)
    g = wide.groupby(key)
    return g.mean(), g.count()


def weibull_fit(x):
    """Two-parameter Weibull (location fixed at 0) by maximum likelihood on positive speeds."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if x.size < 30:
        return dict(k=np.nan, c=np.nan, n=int(x.size), ks_stat=np.nan)
    k, _, c = stats.weibull_min.fit(x, floc=0)
    ks = stats.kstest(x, "weibull_min", args=(k, 0, c)).statistic
    return dict(k=float(k), c=float(c), n=int(x.size), ks_stat=float(ks))


def exceedance_curve(x, thresholds=None):
    """Fraction of valid samples with speed >= threshold."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if thresholds is None:
        thresholds = np.arange(0, 30.5, 0.5)
    thresholds = np.asarray(thresholds, dtype=float)
    frac = np.array([(x >= t).mean() if x.size else np.nan for t in thresholds])
    return pd.DataFrame({"threshold_ms": thresholds, "exceedance_fraction": frac})


def persistence(series: pd.Series, threshold: float, above: bool = True, expected_step: str | None = None):
    """Run lengths (hours) of consecutive samples above (or below) a threshold.

    Gaps in the time axis break runs (a gap is never counted as persistence).
    """
    s = series.dropna().sort_index()
    if s.empty:
        return pd.Series(dtype=float)
    idx = pd.DatetimeIndex(s.index)
    step = pd.Timedelta(expected_step) if expected_step else pd.Series(idx).diff().median()
    cond = (s >= threshold) if above else (s < threshold)
    breaks = (pd.Series(idx).diff() != step).to_numpy() | (cond.to_numpy() != np.roll(cond.to_numpy(), 1))
    run_id = np.cumsum(breaks)
    df = pd.DataFrame({"cond": cond.to_numpy(), "run": run_id})
    runs = df[df["cond"]].groupby("run").size()
    return runs * (step / pd.Timedelta(hours=1))


def calm_high_fractions(x, calm_ms: float, high_ms: float):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return dict(n=0, calm_fraction=np.nan, high_fraction=np.nan)
    return dict(n=int(x.size), calm_fraction=float((x < calm_ms).mean()), high_fraction=float((x > high_ms).mean()))


def wind_rose(speed, direction, n_sectors: int = 16, speed_bins=(0, 3, 6, 9, 12, 15, 20, np.inf)):
    """Frequency table (fraction of valid samples) by direction sector (centred on N) and speed bin."""
    s = np.asarray(speed, dtype=float)
    d = np.asarray(direction, dtype=float)
    m = np.isfinite(s) & np.isfinite(d)
    width = 360.0 / n_sectors
    sector = np.floor(((d[m] + width / 2) % 360) / width).astype(int)
    sb = pd.cut(s[m], bins=list(speed_bins), right=False)
    tab = pd.crosstab(sector, sb, normalize=True) if m.any() else pd.DataFrame()
    tab.index = [f"{i * width:.1f}" for i in tab.index]
    return tab


def temporal_variability(series: pd.Series, window: str = "1D"):
    """Std / mean of wind speed within windows. This is TEMPORAL VARIABILITY of the sampled series,
    not turbulence intensity (which needs <= 10-min sampling of high-rate data)."""
    s = series.dropna()
    r = s.resample(window)
    return pd.DataFrame({"std": r.std(), "mean": r.mean(), "n": r.count(), "cv": r.std() / r.mean()})


def turbulence_intensity(series: pd.Series, averaging: str = "10min", max_sampling_s: float = 1.0):
    """TI = std/mean within averaging windows, ONLY for high-rate data (e.g. lidar / sonic, <= 1 s).

    Returns (result, message). result is None when the sampling cannot support TI (e.g. reanalysis).
    """
    s = series.dropna().sort_index()
    if len(s) < 3:
        return None, "insufficient samples"
    dt = pd.Series(pd.DatetimeIndex(s.index)).diff().median().total_seconds()
    if dt > max_sampling_s:
        return None, (f"turbulence intensity unavailable: median sampling interval {dt:.0f} s exceeds "
                      f"{max_sampling_s} s; hourly/3-hourly reanalysis cannot resolve turbulence")
    r = s.resample(averaging)
    return pd.DataFrame({"TI": r.std() / r.mean(), "n": r.count()}), "ok"
