"""Experimental kite data import with user column mapping.

Expected (canonical) variables — any subset may be present:
  time_utc [ISO 8601 or epoch s], lat [deg], lon [deg], gps_alt_m [m MSL], baro_pressure_pa [Pa],
  baro_alt_m [m, device-computed], air_temp_c [deg C], wind_speed_ms [m/s, onboard/ground anemometer],
  wind_dir_deg [deg from], tether_tension_N [N], acc_x/acc_y/acc_z [m s-2], gyro_x/gyro_y/gyro_z [rad s-1]
Unit conversion is explicit: the mapping may specify a multiplicative scale per column.
"""
from __future__ import annotations

import pandas as pd

CANONICAL = ["time_utc", "lat", "lon", "gps_alt_m", "baro_pressure_pa", "baro_alt_m", "air_temp_c", "wind_speed_ms",
             "wind_dir_deg", "tether_tension_N", "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]


def guess_mapping(columns) -> dict:
    hints = {"time_utc": ["time", "timestamp", "utc"], "lat": ["lat"], "lon": ["lon", "lng"], "gps_alt_m": ["gps_alt", "alt_gps", "altitude"],
             "baro_pressure_pa": ["pressure", "baro_p"], "baro_alt_m": ["baro_alt"], "air_temp_c": ["temp"],
             "wind_speed_ms": ["wind_speed", "ws"], "wind_dir_deg": ["wind_dir", "wd"], "tether_tension_N": ["tension", "load", "force"]}
    m = {}
    low = {c.lower(): c for c in columns}
    for k, hs in hints.items():
        for lc, c in low.items():
            if any(h in lc for h in hs) and c not in m.values():
                m[k] = c
                break
    return m


def apply_mapping(raw: pd.DataFrame, mapping: dict, scales: dict | None = None, time_is_epoch: bool = False,
                  source_timezone: str = "UTC") -> pd.DataFrame:
    scales = scales or {}
    out = pd.DataFrame()
    for canon, col in mapping.items():
        if canon not in CANONICAL:
            raise ValueError(f"unknown canonical variable {canon}")
        if col not in raw.columns:
            raise ValueError(f"column {col!r} not in file")
        out[canon] = raw[col]
    if "time_utc" not in out:
        raise ValueError("a time column must be mapped")
    t = pd.to_datetime(out["time_utc"], unit="s" if time_is_epoch else None, errors="coerce")
    if t.dt.tz is None:
        t = t.dt.tz_localize(source_timezone)
    out["time_utc"] = t.dt.tz_convert("UTC").dt.tz_localize(None)
    for c in out.columns:
        if c != "time_utc":
            out[c] = pd.to_numeric(out[c], errors="coerce") * float(scales.get(c, 1.0))
    return out.sort_values("time_utc").reset_index(drop=True)
