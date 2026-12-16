"""Live forecast -> kite power, for the dashboard's location checker.

Pipeline for one point (lat, lon):
  1. fetch an hourly 7-day forecast from the free Open-Meteo API (ECMWF IFS 0.25 deg open data): 100 m wind, 10 m wind,
     2 m temperature, surface pressure, and temperature + geopotential height on 1000/925/850/700 hPa.
     Boundary-layer height is only offered for the 9 km IFS HRES model, so it is fetched separately; if that fails the
     atlas value of the nearest cell is used and the result says so.
  2. build the 11 features of the profile model exactly as in training (era5pinn.dataset.FEATURES)
  3. the trained network turns the 100 m wind into wind speeds at 100-500 m (below 3 m/s at 100 m: 1/7 power law, the same
     rule as in E3)
  4. the kite power table of the chosen configuration gives cycle power at each altitude; the best altitude per hour is kept.

What is NOT the same as in training. ERA5 pressure levels were 1000-800 hPa every 25 hPa; the forecast API offers fewer
levels, so the stability feature dtheta/dz (300 m reference) is computed from potential temperature interpolated to 300 m
instead of taken from the nearest level. The forecast model (IFS) and ERA5 (IFS reanalysis) are close relatives but not the
same system, so the live numbers are a forecast-driven estimate, not a validated prediction.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

KAPPA_EXP = 0.2857
G0 = 9.80665
R_AIR = 287.05
API = "https://api.open-meteo.com/v1/forecast"
GEOCODE = "https://nominatim.openstreetmap.org/reverse"
UA = "india-awe-atlas-dashboard/0.5 (research use)"
LEVELS = (1000, 925, 850, 700)
MIN_U100 = 3.0
IST_OFFSET_H = 5.5


class LiveUnavailable(RuntimeError):
    """The forecast could not be fetched or is incomplete (no network, API change, point outside coverage)."""


# --------------------------------------------------------------------------------------------- fetching
def _get_json(url, params, timeout, session=None):
    import requests
    get = session.get if session is not None else requests.get
    try:
        r = get(url, params=params, headers={"User-Agent": UA}, timeout=timeout)
    except Exception as e:  # network errors of any kind
        raise LiveUnavailable(f"{type(e).__name__}: {str(e)[:160]}") from e
    try:
        j = r.json()
    except Exception as e:
        raise LiveUnavailable(f"HTTP {r.status_code}, answer is not JSON") from e
    if r.status_code != 200 or (isinstance(j, dict) and j.get("error")):
        raise LiveUnavailable(f"HTTP {r.status_code}: {j.get('reason', '') if isinstance(j, dict) else ''}")
    return j


def _hourly_frame(j: dict) -> pd.DataFrame:
    h = j.get("hourly")
    if not h or "time" not in h:
        raise LiveUnavailable("answer has no hourly block")
    df = pd.DataFrame({k: pd.to_numeric(pd.Series(v), errors="coerce") for k, v in h.items() if k != "time"})
    df.index = pd.to_datetime(h["time"])
    return df


def fetch_forecast(lat: float, lon: float, days: int = 7, timeout: float = 20.0, session=None) -> pd.DataFrame:
    """Hourly forecast in UTC from now to now + `days`. Columns: s100, s10, t2m_C, sp_hPa, T{p}, Z{p}, blh (NaN if unavailable).
    df.attrs: elevation_m (API grid/DEM elevation), blh_source, model, fetched_utc."""
    hourly = ["wind_speed_100m", "wind_speed_10m", "temperature_2m", "surface_pressure"]
    hourly += [f"temperature_{p}hPa" for p in LEVELS] + [f"geopotential_height_{p}hPa" for p in LEVELS]
    j = _get_json(API, dict(latitude=round(lat, 4), longitude=round(lon, 4), hourly=",".join(hourly), models="ecmwf_ifs025",
                            wind_speed_unit="ms", timezone="UTC", forecast_days=days + 1), timeout, session)
    raw = _hourly_frame(j)
    need = ["wind_speed_100m", "temperature_2m", "surface_pressure"]
    miss = [c for c in need if c not in raw or raw[c].isna().all()]
    if miss:
        raise LiveUnavailable(f"forecast lacks {miss}")
    df = pd.DataFrame(index=raw.index)
    df["s100"] = raw["wind_speed_100m"]
    df["s10"] = raw.get("wind_speed_10m", np.nan)
    df["t2m_C"] = raw["temperature_2m"]
    df["sp_hPa"] = raw["surface_pressure"]
    for p in LEVELS:
        df[f"T{p}"] = raw.get(f"temperature_{p}hPa", np.nan)
        df[f"Z{p}"] = raw.get(f"geopotential_height_{p}hPa", np.nan)
    df["blh"] = np.nan
    df.attrs.update(elevation_m=float(j.get("elevation", np.nan)), blh_source="none", model="ECMWF IFS 0.25 deg (Open-Meteo)",
                    fetched_utc=pd.Timestamp.now("UTC").tz_localize(None).isoformat(timespec="seconds"))
    try:
        jb = _get_json(API, dict(latitude=round(lat, 4), longitude=round(lon, 4), hourly="boundary_layer_height", models="ecmwf_ifs",
                                 timezone="UTC", forecast_days=days + 1), timeout, session)
        b = _hourly_frame(jb).get("boundary_layer_height")
        if b is not None and b.notna().any():
            df["blh"] = b.reindex(df.index)
            df.attrs["blh_source"] = "ECMWF IFS HRES 9 km (Open-Meteo)"
    except LiveUnavailable:
        pass
    now = pd.Timestamp.now("UTC").tz_localize(None).floor("h")
    df = df[(df.index >= now) & (df.index <= now + pd.Timedelta(hours=24 * days))]
    if df.empty or df["s100"].isna().all():
        raise LiveUnavailable("forecast window is empty")
    return df


def reverse_geocode(lat: float, lon: float, timeout: float = 10.0, session=None) -> dict:
    """Place name from OpenStreetMap Nominatim. Never raises: returns {} when the service is unreachable."""
    try:
        j = _get_json(GEOCODE, dict(lat=lat, lon=lon, format="jsonv2", zoom=10, addressdetails=1, **{"accept-language": "en"}), timeout, session)
    except LiveUnavailable:
        return {}
    a = j.get("address", {}) if isinstance(j, dict) else {}
    place = a.get("village") or a.get("town") or a.get("city") or a.get("hamlet") or a.get("suburb") or ""
    return {"display": j.get("display_name", ""), "place": place, "district": a.get("state_district") or a.get("county") or "",
            "state": a.get("state", ""), "country": a.get("country", ""), "country_code": (a.get("country_code") or "").upper()}


# --------------------------------------------------------------------------------------------- features
def dthdz_300(h_levels, theta_levels, theta2, valid) -> np.ndarray:
    """Potential-temperature gradient [K/km] between 2 m and 300 m above ground, from the levels that are above ground and
    below 1000 m. theta is interpolated linearly to 300 m; if no valid level reaches 300 m the highest valid level is used.
    NaN where no level is valid."""
    n = h_levels.shape[0]
    out = np.full(n, np.nan)
    for i in range(n):
        m = valid[i] & np.isfinite(h_levels[i]) & np.isfinite(theta_levels[i])
        if not m.any() or not np.isfinite(theta2[i]):
            continue
        order = np.argsort(h_levels[i][m])
        hh = np.concatenate([[2.0], h_levels[i][m][order]])
        tt = np.concatenate([[theta2[i]], theta_levels[i][m][order]])
        href = min(300.0, hh[-1])
        out[i] = (np.interp(href, hh, tt) - theta2[i]) / max(href - 2.0, 1.0) * 1000.0
    return out


def compute_features(df: pd.DataFrame, lat: float, lon: float, elev_km: float, log10_z0: float, blh_default_m: float,
                     elevation_m: float | None = None, levels=None) -> dict:
    """Features and raw columns for each forecast hour (same dictionary keys as e3.engine.profile_inputs where they exist).
    elevation_m: surface elevation used to turn geopotential height (above sea level) into height above ground; defaults to
    the API's elevation."""
    if levels is None:                                    # use every pressure level present in the frame
        levels = tuple(sorted(int(c[1:]) for c in df.columns if c.startswith("Z") and c[1:].isdigit()))[::-1]
    elev = df.attrs.get("elevation_m", np.nan) if elevation_m is None else elevation_m
    if not np.isfinite(elev):
        elev = elev_km * 1000.0
    s100 = df["s100"].to_numpy(float)
    t2m = df["t2m_C"].to_numpy(float) + 273.15
    sp = df["sp_hPa"].to_numpy(float) * 100.0
    plev = np.array(levels, float)
    Z = np.column_stack([df[f"Z{p}"].to_numpy(float) for p in levels])
    T = np.column_stack([df[f"T{p}"].to_numpy(float) + 273.15 for p in levels])
    h = Z - elev
    valid = (h > 5.0) & (plev[None, :] * 100.0 < sp[:, None]) & (h <= 1000.0)
    th2 = t2m * (100000.0 / sp) ** KAPPA_EXP
    thl = T * (1000.0 / plev[None, :]) ** KAPPA_EXP
    dthdz = dthdz_300(h, thl, th2, valid)
    blh = df["blh"].to_numpy(float) if "blh" in df else np.full(len(df), np.nan)
    blh_filled = np.where(np.isfinite(blh), blh, blh_default_m)
    times = df.index.to_numpy().astype("datetime64[m]")
    hour_utc = (times - times.astype("datetime64[D]")).astype(int) / 60.0
    solar = (hour_utc + lon / 15.0) % 24.0
    doy = (times.astype("datetime64[D]") - times.astype("datetime64[Y]")).astype(int) + 1
    n = len(df)
    F = np.column_stack([np.full(n, lat), np.full(n, lon), np.full(n, elev_km), np.full(n, log10_z0),
                         np.log(np.maximum(blh_filled, 20.0)), dthdz, np.sin(2 * np.pi * solar / 24), np.cos(2 * np.pi * solar / 24),
                         np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25), np.log(np.maximum(s100, 1e-3))])
    ok = (s100 >= MIN_U100) & np.isfinite(dthdz) & np.isfinite(blh_filled) & np.isfinite(F).all(axis=1)
    rho0 = sp / (R_AIR * t2m)
    return dict(F=F, s100=s100, ok=ok, dthdz=dthdz, rho0=rho0, t2m=t2m, blh_from_model=np.isfinite(blh), times=df.index)


# --------------------------------------------------------------------------------------------- power
@dataclass
class PowerTables:
    altitudes: np.ndarray
    wind: np.ndarray
    rho: np.ndarray
    P: np.ndarray            # (alt, rho, wind) net cycle electrical power [W]
    rated_W: float
    config_id: str

    @classmethod
    def load(cls, path) -> "PowerTables":
        z = np.load(Path(path), allow_pickle=False)
        return cls(z["altitudes"], z["wind"], z["rho"], z["P"], float(z["rated_W"]), str(z["config_id"]))

    def save(self, path):
        np.savez(Path(path), altitudes=self.altitudes, wind=self.wind, rho=self.rho, P=self.P, rated_W=self.rated_W,
                 config_id=self.config_id)

    def power_w(self, speed: np.ndarray, rho_alt: np.ndarray) -> np.ndarray:
        """speed, rho_alt: (n, n_alt) at the table altitudes -> (n, n_alt) power [W]; outside the grid -> 0."""
        from scipy.interpolate import RegularGridInterpolator
        f = RegularGridInterpolator((self.altitudes, self.rho, self.wind), self.P, bounds_error=False, fill_value=np.nan)
        n, na = speed.shape
        A = np.broadcast_to(self.altitudes[None, :], (n, na))
        pts = np.stack([A.ravel(), np.clip(rho_alt, self.rho[0], self.rho[-1]).ravel(), np.nan_to_num(speed).ravel()], axis=-1)
        out = f(pts).reshape(n, na)
        return np.where(np.isfinite(out) & np.isfinite(speed), out, 0.0)


def forecast_power(model, tables: PowerTables, df: pd.DataFrame, lat: float, lon: float, elev_km: float, log10_z0: float,
                   blh_default_m: float, elevation_m: float | None = None) -> dict:
    """Hourly kite power at each altitude for the forecast, with the profile network and with the 1/7 power law."""
    from awe_atlas.e3.engine import network_speed
    P = compute_features(df, lat, lon, elev_km, log10_z0, blh_default_m, elevation_m)
    alts = tables.altitudes
    s_net = network_speed(model, P, alts)
    s_pl = P["s100"][:, None] * (alts[None, :] / 100.0) ** (1 / 7)
    rho_alt = P["rho0"][:, None] * np.exp(-alts[None, :] * G0 / (R_AIR * P["t2m"][:, None]))
    pw_net, pw_pl = tables.power_w(s_net, rho_alt), tables.power_w(s_pl, rho_alt)
    k = pw_net.argmax(1)
    best = pd.DataFrame({"time_utc": P["times"], "wind100_ms": P["s100"], "best_alt_m": alts[k],
                         "wind_best_alt_ms": s_net[np.arange(len(k)), k], "power_kW": pw_net.max(1) / 1000.0,
                         "power_kW_powerlaw": pw_pl.max(1) / 1000.0, "stability_dthdz_Kkm": P["dthdz"],
                         "used_network": P["ok"]})
    best["time_ist"] = best["time_utc"] + pd.Timedelta(hours=IST_OFFSET_H)
    best["capacity_factor_pct"] = 100 * best["power_kW"] * 1000.0 / tables.rated_W
    return {"hourly": best, "speed_net": s_net, "speed_powerlaw": s_pl, "power_net_W": pw_net, "power_pl_W": pw_pl, "altitudes": alts,
            "blh_from_model_pct": float(100 * np.mean(P["blh_from_model"])), "network_used_pct": float(100 * np.mean(P["ok"]))}


def daily_summary(hourly: pd.DataFrame) -> pd.DataFrame:
    """Per Indian-standard-time day: mean 100 m wind, mean power, energy, share of hours the kite produces."""
    h = hourly.copy()
    h["date"] = h["time_ist"].dt.date
    g = h.groupby("date")
    out = pd.DataFrame({"hours": g.size(), "mean_wind_100m_ms": g["wind100_ms"].mean(), "mean_power_kW": g["power_kW"].mean(),
                        "energy_kWh": g["power_kW"].sum(), "hours_producing_pct": g["power_kW"].apply(lambda s: 100 * float((s > 0).mean())),
                        "typical_best_alt_m": g["best_alt_m"].median()})
    return out.reset_index()
