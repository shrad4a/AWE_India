"""Matching reanalysis profiles to radiosonde observations.

Rules
  * time: radiosonde observation time (release time if known, else nominal hour) is matched to the
    nearest reanalysis time stamp within ``max_offset``; unmatched soundings are counted, not dropped
    silently. Radiosondes are discrete balloon soundings (typically 00/12 UTC), not continuous data.
  * vertical: reanalysis u, v are interpolated (linear in ln z) to each OBSERVED height. Observed
    levels outside the reanalysis profile's vertical range are excluded (no extrapolation).
    Interpolated model values are not new observations: the sample count is the number of observed
    levels.
  * space: the caller supplies the reanalysis column for the station (nearest or bilinear); the
    horizontal representativeness difference (point vs grid-box) is a documented error source.
  * balloon drift is ignored in v0.1 (sounding lat/lon from the header is the launch position); this is
    a documented limitation that grows with height.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from awe_atlas.atmospheric.wind_calculations import wind_direction_met, wind_speed
from awe_atlas.atmospheric.wind_profiles import interpolate_profile


def match_times(obs_times, model_times, max_offset=pd.Timedelta(minutes=30)):
    """Map each observation time to nearest model time; returns DataFrame obs_time, model_time, offset."""
    mt = pd.DatetimeIndex(sorted(pd.unique(pd.to_datetime(model_times))))
    ot = pd.DatetimeIndex(sorted(pd.unique(pd.to_datetime(pd.Series(obs_times).dropna()))))
    if len(mt) == 0 or len(ot) == 0:
        return pd.DataFrame(columns=["obs_time", "model_time", "offset", "matched"])
    pos = mt.searchsorted(ot)
    lo = np.clip(pos - 1, 0, len(mt) - 1)
    hi = np.clip(pos, 0, len(mt) - 1)
    d_lo = np.abs(ot - mt[lo])
    d_hi = np.abs(mt[hi] - ot)
    pick = np.where(d_hi < d_lo, hi, lo)
    off = np.abs(ot - mt[pick])
    return pd.DataFrame({"obs_time": ot, "model_time": mt[pick], "offset": off, "matched": off <= max_offset})


def match_profiles(model_df: pd.DataFrame, obs_df: pd.DataFrame, max_offset_minutes: float = 30.0,
                   max_height_agl_m: float = 3000.0, obs_time_col: str = "obs_time_utc") -> tuple[pd.DataFrame, dict]:
    """Pair model and observed winds at observed heights.

    model_df: harmonised long table (time_utc, height_agl_m, u_ms, v_ms) for ONE source and column.
    obs_df:   IGRA table after ``igra.add_derived`` (obs_time_utc, height_agl_m, u_ms, v_ms, wind_ok).
    Returns (pairs, stats). pairs columns: obs_time, model_time, height_agl_m, u/v/speed/dir for obs and model.
    """
    obs = obs_df[obs_df["wind_ok"] & obs_df["height_agl_m"].between(0, max_height_agl_m, inclusive="right")]
    tm = match_times(obs[obs_time_col], model_df["time_utc"], pd.Timedelta(minutes=max_offset_minutes))
    stats = {"n_soundings": int(obs[obs_time_col].nunique()), "n_soundings_time_matched": int(tm["matched"].sum()) if len(tm) else 0,
             "n_obs_levels": int(len(obs)), "n_levels_outside_model_range": 0}
    if tm.empty or not tm["matched"].any():
        return pd.DataFrame(), stats
    mg = {t: g for t, g in model_df.groupby("time_utc")}
    out = []
    for _, row in tm[tm["matched"]].iterrows():
        o = obs[obs[obs_time_col] == row["obs_time"]]
        m = mg.get(row["model_time"])
        if m is None or o.empty:
            continue
        z_obs = o["height_agl_m"].to_numpy(float)
        um, _ = interpolate_profile(m["height_agl_m"], m["u_ms"], z_obs)
        vm, _ = interpolate_profile(m["height_agl_m"], m["v_ms"], z_obs)
        ok = np.isfinite(um) & np.isfinite(vm)
        stats["n_levels_outside_model_range"] += int((~ok).sum())
        out.append(pd.DataFrame({"obs_time": row["obs_time"], "model_time": row["model_time"],
                                 "offset_min": row["offset"].total_seconds() / 60.0, "height_agl_m": z_obs[ok],
                                 "u_obs": o["u_ms"].to_numpy(float)[ok], "v_obs": o["v_ms"].to_numpy(float)[ok],
                                 "u_mod": um[ok], "v_mod": vm[ok]}))
    if not out:
        return pd.DataFrame(), stats
    pairs = pd.concat(out, ignore_index=True)
    pairs["spd_obs"] = wind_speed(pairs.u_obs, pairs.v_obs)
    pairs["spd_mod"] = wind_speed(pairs.u_mod, pairs.v_mod)
    pairs["dir_obs"] = wind_direction_met(pairs.u_obs, pairs.v_obs)
    pairs["dir_mod"] = wind_direction_met(pairs.u_mod, pairs.v_mod)
    stats["n_pairs"] = int(len(pairs))
    return pairs, stats
