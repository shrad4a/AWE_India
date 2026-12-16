"""Altitude assessment: modelled energy versus operating altitude, with interannual spread.

For each candidate altitude h (within the configuration's [min_altitude, max_altitude] AND the
available data range — never extrapolated), the tether interval is shifted so that the mean kite
height equals h (stroke length kept), a power table is built, and the time series at h is evaluated.
Objectives: annual_energy, operational_hours, energy_per_area, energy_p90 (interannual lower decile).
The reported optimum is an estimate with its year-to-year range; neighbouring altitudes whose mean
energy lies within the interannual standard error of the best are reported as an 'indistinguishable' band.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from awe_atlas.awe.configurations import AWEConfiguration
from awe_atlas.awe.energy import energy_timeseries, summarise_energy
from awe_atlas.awe.pumping_cycle import CycleParams

OBJECTIVES = ("annual_energy", "operational_hours", "energy_per_area", "energy_p90")


def altitude_scan(cfg: AWEConfiguration, speed_wide: pd.DataFrame, density_wide: pd.DataFrame | None,
                  altitudes=None, objective: str = "annual_energy", wind_grid=None, density_grid=None) -> dict:
    if objective not in OBJECTIVES:
        raise ValueError(objective)
    hmin, hmax = float(cfg.value("min_altitude_m")), float(cfg.value("max_altitude_m"))
    avail = np.array(sorted(float(c) for c in speed_wide.columns))
    if altitudes is None:
        altitudes = avail
    altitudes = [h for h in altitudes if hmin <= h <= hmax and avail.min() <= h <= avail.max() and h in avail]
    excluded = [float(h) for h in avail if h not in altitudes]
    rows, details = [], {}
    for h in altitudes:
        try:
            p = CycleParams.from_config(cfg, operating_altitude_m=h)
        except ValueError as e:
            excluded.append(h)
            details[h] = {"error": str(e)}
            continue
        rho = density_wide[h] if density_wide is not None and h in density_wide else 1.225
        ts = energy_timeseries(speed_wide[h], rho, p, wind_grid=wind_grid, density_grid=density_grid)
        s = summarise_energy(ts)
        ann = s["annual"]
        full = ann[ann["coverage"] >= 0.9] if not ann.empty else ann
        e = full["energy_kWh"] if len(full) else pd.Series(dtype=float)
        rows.append(dict(altitude_m=h, mean_annual_energy_kWh=float(e.mean()) if len(e) else np.nan,
                         interannual_sd_kWh=float(e.std(ddof=1)) if len(e) > 1 else np.nan,
                         p90_interannual_kWh=float(np.quantile(e, 0.1)) if len(e) >= 3 else np.nan,
                         n_complete_years=int(len(e)), mean_power_W=s["mean_power_W"], capacity_factor=s["capacity_factor"],
                         operating_hours_per_valid_year=s["hours_by_state"]["operating"] / max(s["n_valid"] * s["dt_hours"] / 8766.0, 1e-9),
                         energy_per_area_kWh_m2=float(e.mean()) / p.S if len(e) else np.nan,
                         mean_power_per_area_Wm2=s["mean_power_W"] / p.S))
        details[h] = s
    table = pd.DataFrame(rows)
    if table.empty:
        return {"table": table, "optimum": None, "excluded_altitudes": excluded,
                "message": "no altitude satisfies both the configuration limits and the data range"}
    col = {"annual_energy": "mean_annual_energy_kWh", "operational_hours": "operating_hours_per_valid_year",
           "energy_per_area": "energy_per_area_kWh_m2", "energy_p90": "p90_interannual_kWh"}[objective]
    if table[col].notna().sum() == 0 and objective in ("annual_energy", "energy_per_area", "energy_p90"):
        col = "mean_power_W"  # fall back when no complete year exists; stated in the result
        fallback = True
    else:
        fallback = False
    best = table.loc[table[col].idxmax()]
    band = None
    if col == "mean_annual_energy_kWh" and np.isfinite(best["interannual_sd_kWh"]) and best["n_complete_years"] > 1:
        se = best["interannual_sd_kWh"] / np.sqrt(best["n_complete_years"])
        cand = table[table[col] >= best[col] - se]["altitude_m"]
        band = (float(cand.min()), float(cand.max()))
    return {"table": table, "objective": objective, "objective_column": col, "fallback_to_mean_power": fallback,
            "optimum": dict(altitude_m=float(best["altitude_m"]), value=float(best[col]), indistinguishable_band_m=band),
            "excluded_altitudes": sorted(set(excluded)), "details": details,
            "caveat": "Optimum is conditional on the configuration's assumed parameters, the simplified cycle "
                      "model, the reanalysis wind data and the discrete altitude grid."}
