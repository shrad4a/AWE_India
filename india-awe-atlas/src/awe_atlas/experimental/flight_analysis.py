"""Flight summaries and comparison with atmospheric datasets at matched time and height.

A small kite flight is evidence about local wind at the heights and times actually flown. It does
not validate full-scale AWE annual energy and says nothing about heights not reached.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from awe_atlas.atmospheric.wind_profiles import interpolate_profile


def summarise_flight(df: pd.DataFrame) -> dict:
    t = pd.to_datetime(df["time_utc"])
    alt = df.get("altitude_agl_m")
    s = {"start_utc": str(t.min()), "end_utc": str(t.max()), "duration_min": float((t.max() - t.min()).total_seconds() / 60)}
    if alt is not None and alt.notna().any():
        s.update(max_altitude_agl_m=float(alt.max()), median_altitude_agl_m=float(alt.median()),
                 time_above_50m_min=float((alt > 50).sum() * pd.Series(t).diff().dt.total_seconds().median() / 60))
    if "tether_tension_N" in df:
        s.update(mean_tension_N=float(df["tether_tension_N"].mean()), max_tension_N=float(df["tether_tension_N"].max()))
    if "wind_speed_ms" in df:
        s["mean_measured_wind_ms"] = float(df["wind_speed_ms"].mean())
    return s


def compare_with_profiles(flight: pd.DataFrame, model_long: pd.DataFrame, max_offset_min: float = 30.0) -> tuple[pd.DataFrame, dict]:
    """Compare onboard measured wind (if any) with model wind interpolated to the kite's altitude.
    Only heights inside the model profile and actually flown are compared."""
    if "wind_speed_ms" not in flight or flight["wind_speed_ms"].isna().all():
        return pd.DataFrame(), {"message": "no onboard wind measurement: atmospheric comparison not possible "
                                           "(GPS/IMU do not measure wind)"}
    f = flight.dropna(subset=["wind_speed_ms", "altitude_agl_m"]).copy()
    mt = pd.DatetimeIndex(sorted(model_long["time_utc"].unique()))
    rows = []
    for t, g in f.groupby(pd.to_datetime(f["time_utc"]).dt.floor("10min")):
        j = mt.get_indexer([t], method="nearest")[0]
        if j < 0 or abs(mt[j] - t) > pd.Timedelta(minutes=max_offset_min):
            continue
        m = model_long[model_long["time_utc"] == mt[j]]
        z = float(g["altitude_agl_m"].median())
        sp, _ = interpolate_profile(m["height_agl_m"], m["wind_speed_ms"], [z])
        rows.append({"window_utc": t, "model_time": mt[j], "altitude_agl_m": z, "kite_wind_ms": float(g["wind_speed_ms"].mean()),
                     "model_wind_ms": float(sp[0]), "n": len(g)})
    out = pd.DataFrame(rows)
    info = {"n_windows": len(out), "n_outside_model_range": int(out["model_wind_ms"].isna().sum()) if len(out) else 0,
            "max_altitude_compared_m": float(out["altitude_agl_m"].max()) if len(out) else None,
            "scope": "comparison limited to flown heights/times; not validation of AWE energy"}
    if len(out):
        d = (out["model_wind_ms"] - out["kite_wind_ms"]).dropna()
        info.update(bias_ms=float(d.mean()) if len(d) else None, rmse_ms=float(np.sqrt((d ** 2).mean())) if len(d) else None)
    return out, info
