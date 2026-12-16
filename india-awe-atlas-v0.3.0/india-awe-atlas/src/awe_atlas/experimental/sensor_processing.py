"""Sensor processing and quality checks for small experimental kites.

Limitations encoded in outputs:
  * GPS gives ground-relative position/velocity — not atmospheric wind.
  * IMU gives specific force and angular rate — not turbulence.
  * Barometric altitude needs a reference pressure/temperature at launch; the hypsometric equation with
    the launch-site reference is used: z = (Rd Tv / g0) ln(p_ref / p) (isothermal layer approximation).
  * Kite motion responds to wind, control inputs, tether dynamics and aerodynamic forces.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from awe_atlas.atmospheric.coordinates import local_enu
from awe_atlas.utils.units import G0, R_DRY


def baro_altitude_agl(p_pa, p_ref_pa: float, t_ref_c: float) -> np.ndarray:
    return (R_DRY * (t_ref_c + 273.15) / G0) * np.log(p_ref_pa / np.asarray(p_pa, dtype=float))


def process(df: pd.DataFrame, launch: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Adds ENU position, altitude AGL (GPS and/or baro), ground speed; returns (table, QC report)."""
    out = df.copy()
    qc = {"n_samples": int(len(out)), "limitations": [
        "GPS ground-relative motion is not atmospheric wind",
        "IMU accelerations/rates are not atmospheric turbulence",
        "barometric altitude depends on reference pressure/temperature and assumes an isothermal layer"]}
    t = pd.to_datetime(out["time_utc"])
    dt = t.diff().dt.total_seconds()
    qc["median_sample_interval_s"] = float(dt.median()) if len(dt) > 1 else None
    qc["n_duplicate_times"] = int(t.duplicated().sum())
    qc["n_gaps_over_5x_median"] = int((dt > 5 * dt.median()).sum()) if len(dt) > 1 else 0
    qc["missing_fraction"] = {c: float(out[c].isna().mean()) for c in out.columns}
    if {"lat", "lon"} <= set(out.columns) and out[["lat", "lon"]].notna().any().all():
        first = out[["lat", "lon"]].dropna().iloc[0]
        lat0 = (launch or {}).get("lat", first["lat"])
        lon0 = (launch or {}).get("lon", first["lon"])
        alt0 = (launch or {}).get("gps_alt_m", out["gps_alt_m"].dropna().iloc[0] if "gps_alt_m" in out and out["gps_alt_m"].notna().any() else 0.0)
        e, n, u = local_enu(out["lat"], out["lon"], out.get("gps_alt_m", pd.Series(np.nan, index=out.index)), lat0, lon0, alt0)
        out["east_m"], out["north_m"], out["gps_alt_agl_m"] = e, n, u
        dts = dt.to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            out["ground_speed_ms"] = np.hypot(np.diff(e, prepend=np.nan), np.diff(n, prepend=np.nan)) / dts
        qc["gps_speed_implausible"] = int((out["ground_speed_ms"] > 60).sum())
    if "baro_pressure_pa" in out and out["baro_pressure_pa"].notna().any():
        p_ref = (launch or {}).get("p_ref_pa", float(out["baro_pressure_pa"].dropna().iloc[:10].median()))
        t_ref = (launch or {}).get("t_ref_c", float(out["air_temp_c"].dropna().iloc[:10].median()) if "air_temp_c" in out and out["air_temp_c"].notna().any() else 15.0)
        out["baro_alt_agl_m"] = baro_altitude_agl(out["baro_pressure_pa"], p_ref, t_ref)
        qc["baro_reference"] = {"p_ref_pa": p_ref, "t_ref_c": t_ref,
                                "source": "user launch values" if launch and "p_ref_pa" in launch else "median of first 10 samples (assumed on ground)"}
    if "gps_alt_agl_m" in out and "baro_alt_agl_m" in out:
        d = (out["gps_alt_agl_m"] - out["baro_alt_agl_m"]).dropna()
        qc["gps_minus_baro_alt_m"] = {"mean": float(d.mean()), "sd": float(d.std())} if len(d) else None
    out["altitude_agl_m"] = out.get("baro_alt_agl_m", out.get("gps_alt_agl_m"))
    if "tether_tension_N" in out:
        qc["negative_tension_samples"] = int((out["tether_tension_N"] < 0).sum())
    return out, qc
