"""NOAA IGRA v2.2 radiosonde acquisition and parsing.

Formats follow NCEI 'igra2-list-format.txt' and 'igra2-data-format.txt':

Station list (fixed width, 1-based columns):
    ID 1-11, LATITUDE 13-20, LONGITUDE 22-30, ELEVATION 32-37, STATE 39-40, NAME 42-71,
    FSTYEAR 73-76, LSTYEAR 78-81, NOBS 83-88
    Station ID characters 1-2 are the FIPS country code ('IN' = India).

Sounding header record:
    HEADREC 1 ('#'), ID 2-12, YEAR 14-17, MONTH 19-20, DAY 22-23, HOUR 25-26, RELTIME 28-31,
    NUMLEV 33-36, P_SRC 38-45, NP_SRC 47-54, LAT 56-62, LON 64-71
    LAT/LON are degrees x 10000. HOUR = nominal observation hour (UTC), 99 = missing.
    RELTIME = release time HHMM UTC (9999 missing; HH99 = minutes missing).
Data record:
    LVLTYP1 1, LVLTYP2 2, ETIME 4-8, PRESS 10-15, PFLAG 16, GPH 17-21, ZFLAG 22, TEMP 23-27,
    TFLAG 28, RH 29-33, DPDP 35-39, WDIR 41-45, WSPD 47-51
    PRESS Pa; GPH m above sea level; TEMP and DPDP tenths of deg C; RH tenths of %; WDIR deg from N;
    WSPD tenths of m/s. -9999 = missing, -8888 = removed by QC.
    LVLTYP1: 1 standard pressure level, 2 other pressure level, 3 non-pressure level.
    LVLTYP2: 1 surface, 2 tropopause, 0 other.
    PFLAG/ZFLAG/TFLAG: ' ' not checked by climatological checks, 'A' passed tier-1, 'B' passed tier-1 and tier-2.
Verify column positions against the current format file when NCEI publishes a new version.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from awe_atlas.atmospheric.wind_calculations import uv_from_speed_direction
from awe_atlas.atmospheric.vertical_reconstruction import geopotential_to_geometric_height
from awe_atlas.data_acquisition.common import http_get, log
from awe_atlas.utils.configuration import data_dir, load_data_sources
from awe_atlas.utils.provenance import ProvenanceRecord, store_raw_bytes, write_provenance
from awe_atlas.utils.units import G0

STATION_COLSPECS = [(0, 11), (12, 20), (21, 30), (31, 37), (38, 40), (41, 71), (72, 76), (77, 81), (82, 88)]
STATION_NAMES = ["station_id", "lat", "lon", "elevation_m", "state", "name", "first_year", "last_year", "n_obs"]
MISSING, REMOVED = -9999, -8888


def parse_station_list(text: str) -> pd.DataFrame:
    df = pd.read_fwf(io.StringIO(text), colspecs=STATION_COLSPECS, names=STATION_NAMES, dtype={"station_id": str})
    df["country_code"] = df["station_id"].str[:2]
    for c in ("lat", "lon", "elevation_m"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[df["elevation_m"] <= -998, "elevation_m"] = np.nan  # -998.8 = unknown elevation (format doc)
    return df


def fetch_station_list(force: bool = False) -> tuple[pd.DataFrame, Path]:
    """Download (or reuse) the official station list; returns (table, raw path)."""
    src = load_data_sources()["igra2"]
    raw = data_dir() / "raw" / "igra" / "igra2-station-list.txt"
    if raw.exists() and not force:
        return parse_station_list(raw.read_text()), raw
    last_err = None
    for url in (src["station_list_url"], src["station_list_mirror"]):
        try:
            r = http_get(url, timeout=60)
            # versioned name keeps raw files immutable when NCEI updates the list
            stamp = pd.Timestamp.now("UTC").strftime("%Y%m%d")
            path = store_raw_bytes(r.content, f"igra/igra2-station-list_{stamp}.txt")
            raw.parent.mkdir(parents=True, exist_ok=True)
            if not raw.exists():
                raw.write_bytes(r.content)
            write_provenance(ProvenanceRecord(
                dataset_name="IGRA v2.2 station list", provider="NOAA NCEI", product_id="igra2-station-list",
                version="2.2", source_uri=url, acquisition_method="https", licence="NOAA public data"), path)
            return parse_station_list(r.text), path
        except Exception as e:  # noqa: BLE001
            last_err = e
            log.warning("IGRA station list failed from %s: %s", url, e)
    raise RuntimeError(f"IGRA station list unavailable from official URLs: {last_err}")


def indian_stations(stations: pd.DataFrame, code: str = "IN") -> pd.DataFrame:
    return stations[stations["country_code"] == code].reset_index(drop=True)


def _num(s: str) -> float:
    s = s.strip()
    if not s:
        return np.nan
    v = int(s)
    return np.nan if v in (MISSING, REMOVED) else float(v)


def parse_soundings(text: str, min_year: int | None = None, max_gph_m: float | None = None) -> pd.DataFrame:
    """Parse an IGRA2 station data file into one row per level.

    min_year : skip soundings before this year (keeps memory low for century-long records)
    max_gph_m: skip levels whose geopotential height (MSL) exceeds this (missing-GPH levels are kept
               only if pressure >= 50 kPa)
    """
    rows = []
    hdr = None
    skip = False
    for line in text.splitlines():
        if not line:
            continue
        if line[0] == "#":
            year, month, day = int(line[13:17]), int(line[18:20]), int(line[21:23])
            skip = min_year is not None and year < min_year
            if skip:
                continue
            hour = int(line[24:26])
            rel = line[27:31]
            nominal = pd.Timestamp(year=year, month=month, day=day, hour=hour) if hour != 99 else pd.NaT
            rel_h, rel_m = int(rel[:2]), int(rel[2:])
            if rel_h == 99:
                release = pd.NaT
            else:
                release = pd.Timestamp(year=year, month=month, day=day) + pd.Timedelta(hours=rel_h, minutes=0 if rel_m == 99 else rel_m)
            hdr = dict(station_id=line[1:12].strip(), nominal_time_utc=nominal, release_time_utc=release,
                       sounding_lat=int(line[55:62]) / 1e4, sounding_lon=int(line[63:71]) / 1e4)
            continue
        if hdr is None or skip:
            continue
        ln = line.ljust(51)
        if max_gph_m is not None:
            g, pr = _num(ln[16:21]), _num(ln[9:15])
            if (np.isfinite(g) and g > max_gph_m) or (not np.isfinite(g) and not (np.isfinite(pr) and pr >= 50000)):
                continue
        rows.append({**hdr,
                     "lvltyp1": int(ln[0]) if ln[0].strip() else np.nan,
                     "lvltyp2": int(ln[1]) if ln[1].strip() else np.nan,
                     "etime_raw": ln[3:8].strip(),
                     "pressure_pa": _num(ln[9:15]), "pflag": ln[15].strip(),
                     "gph_m": _num(ln[16:21]), "zflag": ln[21].strip(),
                     "temp_c": _num(ln[22:27]) / 10.0, "tflag": ln[27].strip(),
                     "rh_pct": _num(ln[28:33]) / 10.0, "dpdp_c": _num(ln[34:39]) / 10.0,
                     "wdir_deg": _num(ln[40:45]), "wspd_ms": _num(ln[46:51]) / 10.0})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["obs_time_utc"] = df["release_time_utc"].fillna(df["nominal_time_utc"])
    return df


def add_derived(df: pd.DataFrame, station_elevation_m: float) -> pd.DataFrame:
    """u, v (met convention), height AGL from GPH, and a usable-wind flag.

    IGRA GPH is geopotential height above mean sea level; converted to geometric and referenced to the
    station elevation (assumed to be geometric height of the launch site).
    """
    out = df.copy()
    calm = out["wspd_ms"] == 0
    d = out["wdir_deg"].where(~calm, 0.0)
    out["u_ms"], out["v_ms"] = uv_from_speed_direction(out["wspd_ms"], d)
    out.loc[out["wdir_deg"] > 360, ["u_ms", "v_ms"]] = np.nan
    z_geom = geopotential_to_geometric_height(out["gph_m"].to_numpy(float) * G0)
    out["height_agl_m"] = z_geom - station_elevation_m
    # Surface level (LVLTYP2 == 1) with missing GPH is at the launch site: AGL = 0 by definition.
    out.loc[out["lvltyp2"] == 1, "height_agl_m"] = out.loc[out["lvltyp2"] == 1, "height_agl_m"].fillna(0.0)
    out["wind_ok"] = out["wspd_ms"].notna() & out["wdir_deg"].between(0, 360)
    out["height_ok"] = out["height_agl_m"].notna()
    return out


def fetch_station_data(station_id: str, period: str = "por", parse: bool = True):
    """Download one station's zipped data file (period 'por' full record or 'y2d' recent)."""
    if not re.fullmatch(r"[A-Z0-9]{11}", station_id):
        raise ValueError(f"invalid IGRA station id {station_id!r}")
    src = load_data_sources()["igra2"]
    url = (src["data_por_url"] if period == "por" else src["data_y2d_url"]).format(station_id=station_id)
    r = http_get(url, timeout=300)
    path = store_raw_bytes(r.content, f"igra/{Path(url).name}")
    write_provenance(ProvenanceRecord(dataset_name=f"IGRA v2.2 soundings {station_id}", provider="NOAA NCEI",
                                      product_id=f"igra2-data-{period}", version="2.2", source_uri=url,
                                      acquisition_method="https"), path)
    return (read_station_file(path), path) if parse else (None, path)


def read_station_file(path: str | Path, min_year: int | None = None, max_gph_m: float | None = None) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            name = zf.namelist()[0]
            text = zf.read(name).decode("ascii", errors="replace")
    else:
        text = path.read_text(errors="replace")
    return parse_soundings(text, min_year=min_year, max_gph_m=max_gph_m)


def audit(df: pd.DataFrame, start=None, end=None, max_height_agl_m: float = 3000.0) -> dict:
    """Availability audit BEFORE validation: frequency, gaps, vertical coverage, flags."""
    if df.empty:
        return {"n_soundings": 0}
    d = df
    if start is not None:
        d = d[d["obs_time_utc"] >= pd.Timestamp(start)]
    if end is not None:
        d = d[d["obs_time_utc"] <= pd.Timestamp(end)]
    snd = d.groupby("obs_time_utc")
    n = snd.ngroups
    times = pd.Series(sorted(d["obs_time_utc"].dropna().unique()))
    gaps = times.diff().dt.total_seconds() / 86400.0
    low = d[(d.get("height_agl_m", pd.Series(np.nan, index=d.index)) <= max_height_agl_m)] if "height_agl_m" in d else d
    wind_low = low.groupby("obs_time_utc")["wspd_ms"].apply(lambda s: int(s.notna().sum())) if not low.empty else pd.Series(dtype=int)
    by_year = d.groupby(d["obs_time_utc"].dt.year)["obs_time_utc"].nunique()
    by_hour = d.groupby(d["nominal_time_utc"].dt.hour)["obs_time_utc"].nunique()
    return {
        "n_soundings": int(n), "first": str(times.min()) if n else None, "last": str(times.max()) if n else None,
        "soundings_per_year": {int(k): int(v) for k, v in by_year.items()},
        "soundings_by_nominal_hour_utc": {int(k): int(v) for k, v in by_hour.items()},
        "max_gap_days": float(np.nanmax(gaps)) if len(gaps) > 1 else None,
        "n_gaps_over_7_days": int((gaps > 7).sum()),
        "median_wind_levels_below_max_height": float(wind_low.median()) if len(wind_low) else 0.0,
        "fraction_soundings_without_low_level_wind": float((wind_low == 0).mean()) if len(wind_low) else 1.0,
        "flag_counts": {k: d[k].value_counts(dropna=False).to_dict() for k in ("pflag", "zflag", "tflag")},
        "missing_wind_fraction": float(d["wspd_ms"].isna().mean()),
    }
