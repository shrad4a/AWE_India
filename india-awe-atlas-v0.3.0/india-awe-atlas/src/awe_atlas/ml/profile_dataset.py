"""IGRA radiosondes -> training/validation data for the wind-profile PINN (IGRA is the SECONDARY,
observational dataset).

For each Indian station and each sounding:
  * keep levels with valid wind (WSPD, WDIR) up to max_height_m AGL; the surface level (LVLTYP2 = 1)
    is assigned 10 m AGL (surface wind is reported at anemometer height);
  * interpolate u, v linearly in ln z to the target heights, only between two observed levels whose
    vertical gap is <= max_gap_m (no extrapolation, no interpolation across large gaps);
Per station: profile ratio r(z) = mean U(z) / mean U(150 m), computed over soundings that have both
heights (ratio of means — robust to light-wind soundings), with sample counts.
Known limits: soundings are ~00 and ~12 UTC (05:30 / 17:30 IST) only; balloon wind in the lowest
hundreds of metres is less accurate; stations are often at airports/cities.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from awe_atlas.atmospheric.wind_calculations import wind_speed
from awe_atlas.data_acquisition import igra
from awe_atlas.data_acquisition.common import log
from awe_atlas.utils.configuration import data_dir, output_dir

TARGET_HEIGHTS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 800, 1000]


def active_indian_stations(min_last_year: int = 2023) -> pd.DataFrame:
    st, _ = igra.fetch_station_list()
    ind = igra.indian_stations(st)
    return ind[(ind["last_year"] >= min_last_year) & ind["elevation_m"].notna()].reset_index(drop=True)


def download_all(min_last_year: int = 2023, period: str = "por", progress=None) -> pd.DataFrame:
    """Download every active Indian station (full-record 'por' files; only 2015+ is parsed later). Resumable."""
    st = active_indian_stations(min_last_year)
    rows = []
    for i, r in st.iterrows():
        sid = r["station_id"]
        existing = sorted((data_dir() / "raw" / "igra").glob(f"{sid}-data*.zip"))
        status = "cached" if existing else ""
        if not existing:
            for per in dict.fromkeys([period, "por"]):  # fall back to full record if the recent file is absent
                try:
                    igra.fetch_station_data(sid, per, parse=False)
                    status = f"downloaded ({per})"
                    break
                except Exception as e:  # noqa: BLE001
                    status = f"failed: {e}"
                    log.warning("IGRA %s (%s): %s", sid, per, e)
        rows.append({"station_id": sid, "name": r["name"], "status": status})
        if progress:
            progress((i + 1) / len(st), f"{sid} {r['name']}: {status}")
    return pd.DataFrame(rows)


def sounding_profiles(df: pd.DataFrame, heights=TARGET_HEIGHTS, max_height_m: float = 1500.0,
                      max_gap_m: float = 400.0) -> pd.DataFrame:
    """Per sounding interpolated wind speed at target heights (NaN where not supported by data)."""
    d = df[df["wind_ok"]].copy()
    d.loc[d["lvltyp2"] == 1, "height_agl_m"] = 10.0
    d = d[(d["height_agl_m"] > 0) & (d["height_agl_m"] <= max_height_m)]
    H = np.asarray(heights, float)
    out = []
    for t, g in d.groupby("obs_time_utc", sort=True):
        g = g.sort_values("height_agl_m").drop_duplicates("height_agl_m")
        z = g["height_agl_m"].to_numpy(float)
        if len(z) < 2:
            continue
        u, v = g["u_ms"].to_numpy(float), g["v_ms"].to_numpy(float)
        lz = np.log(z)
        idx = np.searchsorted(z, H)
        ok = (idx > 0) & (idx < len(z))
        lo = np.clip(idx - 1, 0, len(z) - 1)
        hi = np.clip(idx, 0, len(z) - 1)
        gap_ok = (z[hi] - z[lo]) <= max_gap_m
        exact = np.isin(H, z)
        w = np.where(hi > lo, (np.log(H) - lz[lo]) / np.where(hi > lo, lz[hi] - lz[lo], 1), 0)
        ui = u[lo] + w * (u[hi] - u[lo])
        vi = v[lo] + w * (v[hi] - v[lo])
        spd = np.where((ok & gap_ok) | exact, wind_speed(ui, vi), np.nan)
        if exact.any():
            for j in np.where(exact)[0]:
                k = np.where(z == H[j])[0][0]
                spd[j] = wind_speed(u[k], v[k])
        out.append(pd.Series(spd, index=H, name=t))
    if not out:
        return pd.DataFrame(columns=H)
    return pd.DataFrame(out)


def station_ratios(prof: pd.DataFrame) -> pd.DataFrame:
    """r(z) = mean U(z) / mean U(150) over soundings with both values; plus counts and means."""
    rows = []
    if 150.0 not in prof.columns:
        return pd.DataFrame()
    for h in prof.columns:
        both = pd.DataFrame({"u150": prof[150.0], "uh": prof[h]}).dropna()
        if len(both) == 0:
            continue
        u150, uh = both["u150"].mean(), both["uh"].mean()
        rows.append({"height_m": float(h), "n": int(len(both)), "U_mean": float(uh), "U150_mean": float(u150),
                     "ratio": float(uh / u150) if u150 > 0 else np.nan})
    return pd.DataFrame(rows)


def build_training_table(min_last_year: int = 2023, start: str = "2015-01-01", min_n: int = 100,
                         max_gap_m: float = 400.0, progress=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (training table, per-station audit). Saves both to outputs/pinn/."""
    st = active_indian_stations(min_last_year)
    rows, audit = [], []
    for i, r in st.iterrows():
        sid = r["station_id"]
        files = sorted((data_dir() / "raw" / "igra").glob(f"{sid}-data*.zip"))
        if not files:
            audit.append({"station_id": sid, "name": r["name"], "status": "not downloaded"})
            continue
        try:
            y0 = pd.Timestamp(start).year
            df = pd.concat([igra.read_station_file(f, min_year=y0, max_gph_m=float(r["elevation_m"]) + 2500.0) for f in files],
                           ignore_index=True)
            if df.empty:
                raise ValueError(f"no soundings since {start}")
            df = df[df["obs_time_utc"] >= pd.Timestamp(start)]
            df = igra.add_derived(df, float(r["elevation_m"]))
            prof = sounding_profiles(df, max_gap_m=max_gap_m)
            rat = station_ratios(prof)
        except Exception as e:  # noqa: BLE001
            audit.append({"station_id": sid, "name": r["name"], "status": f"error: {e}"})
            continue
        n150 = int(prof[150.0].notna().sum()) if 150.0 in prof else 0
        audit.append({"station_id": sid, "name": r["name"], "status": "ok", "n_soundings": int(len(prof)),
                      "n_with_150m": n150, "first": str(df["obs_time_utc"].min()), "last": str(df["obs_time_utc"].max())})
        rat = rat[rat["n"] >= min_n]
        for _, q in rat.iterrows():
            rows.append({"station_id": sid, "name": r["name"], "lat": float(r["lat"]), "lon": float(r["lon"]),
                         "elev_m": float(r["elevation_m"]), **q.to_dict()})
        if progress:
            progress((i + 1) / len(st), f"{sid} {r['name']}")
    tab, aud = pd.DataFrame(rows), pd.DataFrame(audit)
    d = output_dir() / "pinn"
    d.mkdir(parents=True, exist_ok=True)
    tab.to_csv(d / "igra_profile_training_table.csv", index=False)
    aud.to_csv(d / "igra_station_audit.csv", index=False)
    return tab, aud


def load_training_table() -> pd.DataFrame | None:
    p = output_dir() / "pinn" / "igra_profile_training_table.csv"
    return pd.read_csv(p) if p.exists() else None
