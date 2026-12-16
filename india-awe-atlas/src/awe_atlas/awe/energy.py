"""Energy assessment from wind time series and the cycle model.

Quantities (never interchangeable):
  wind_power_density_Wm2   ATMOSPHERIC RESOURCE           0.5 rho V^3
  loyd_bound_W             THEORETICAL AERODYNAMIC POWER  idealised Loyd bound (no losses, no retraction)
  P_cycle_W                MODELLED AWE CYCLE POWER       net electrical, cycle-averaged (pumping_cycle)
  operational energy       MODELLED, OPERATIONALLY CONSTRAINED  P_cycle within cut-in/cut-out & availability
Measured electricity from experiments is handled separately (experimental module) and never mixed in.

Annual energy is the sum over valid time steps of P_cycle(t) * dt (never peak power x hours).
Capacity factor CF = mean(P_cycle over valid steps) / P_rated_electrical, time basis = valid steps.
Years with incomplete data are reported with their coverage fraction and are NOT gap-filled; an
optional coverage-normalised value (sum / coverage) is reported separately and labelled as such.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from awe_atlas.atmospheric.wind_calculations import wind_power_density
from awe_atlas.atmospheric.wind_profiles import IMD_SEASONS, season_of
from awe_atlas.awe.aerodynamics import loyd_crosswind_power_upper_bound
from awe_atlas.awe.operational_limits import classify, hours_by_state
from awe_atlas.awe.pumping_cycle import CycleParams, interpolate_power, power_table


def _dt_hours(index: pd.DatetimeIndex) -> float:
    if len(index) < 2:
        return 1.0
    return float(pd.Series(index).diff().median() / pd.Timedelta(hours=1))


def energy_timeseries(speed: pd.Series, density: pd.Series | float, params: CycleParams, table: dict | None = None,
                      availability: float = 1.0, wind_grid=None, density_grid=None) -> pd.DataFrame:
    """Per time-step modelled power at one operating altitude. ``availability`` is an explicit
    technical-availability factor (default 1.0 = none applied) recorded in the output."""
    idx = pd.DatetimeIndex(speed.index)
    rho = density.reindex(idx).to_numpy(float) if isinstance(density, pd.Series) else np.full(len(idx), float(density))
    rho = np.where(np.isfinite(rho), rho, np.nan)
    if table is None:
        table = power_table(params, wind_grid if wind_grid is not None else np.arange(0, 40.25, 0.25),
                            density_grid if density_grid is not None else np.arange(0.80, 1.40, 0.05))
    v = speed.to_numpy(float)
    P = interpolate_power(table, v, rho)
    states = classify(v, P, params.v_cut_in, params.v_cut_out)
    # invalid = missing inputs, or inside the operating window but outside the power-table grid
    invalid = ~np.isfinite(v) | ~np.isfinite(rho) | (~np.isfinite(P) & ~np.isin(states, (1, 3)))
    states = np.where(invalid, 0, states)
    P = np.where(invalid, np.nan, np.where(states == 2, P, 0.0))
    df = pd.DataFrame({"wind_speed_ms": v, "air_density_kgm3": rho,
                       "wind_power_density_Wm2": wind_power_density(rho, v),
                       "P_cycle_W": P, "P_operational_W": P * availability, "state": states}, index=idx)
    df.attrs.update(availability=availability, dt_hours=_dt_hours(idx), rated_power_W=params.P_rated,
                    mean_altitude_m=params.mean_altitude)
    return df


def summarise_energy(ts: pd.DataFrame, seasons=IMD_SEASONS, expected_steps_per_year: float | None = None) -> dict:
    dt = ts.attrs.get("dt_hours", _dt_hours(ts.index))
    P_rated = ts.attrs.get("rated_power_W", np.nan)
    valid = ts["P_cycle_W"].notna()
    yr = ts.groupby(ts.index.year)
    per_year = []
    for y, g in yr:
        n_exp = expected_steps_per_year or (pd.Timestamp(f"{y + 1}-01-01") - pd.Timestamp(f"{y}-01-01")) / pd.Timedelta(hours=dt)
        nv = int(g["P_cycle_W"].notna().sum())
        e = float(g["P_operational_W"].sum(skipna=True) * dt / 1000.0)
        per_year.append(dict(year=int(y), energy_kWh=e, valid_steps=nv, expected_steps=int(n_exp),
                             coverage=nv / n_exp, energy_coverage_normalised_kWh=e / (nv / n_exp) if nv else np.nan))
    py = pd.DataFrame(per_year)
    month = ts.groupby(ts.index.month)["P_operational_W"].agg(["mean", "count"])
    month["mean_daily_energy_kWh"] = month["mean"] * 24 / 1000.0
    seas = ts.groupby(season_of(ts.index.month, seasons))["P_operational_W"].agg(["mean", "count"])
    states = hours_by_state(ts["state"].to_numpy(), dt)
    meanP = float(ts.loc[valid, "P_operational_W"].mean()) if valid.any() else np.nan
    return {
        "quantity": "modelled AWE cycle energy (net electrical, cycle-averaged), operationally constrained",
        "mean_power_W": meanP,
        "capacity_factor": meanP / P_rated if P_rated else np.nan,
        "capacity_factor_definition": "mean net cycle electrical power over valid time steps / rated electrical power",
        "annual": py, "monthly": month, "seasonal": seas, "hours_by_state": states,
        "dt_hours": dt, "n_valid": int(valid.sum()), "n_missing": int((~valid).sum()),
        "availability_factor": ts.attrs.get("availability", 1.0),
    }


def loss_breakdown(params: CycleParams, v_w: np.ndarray, rho: np.ndarray) -> pd.DataFrame:
    """Mean energy flow decomposition over the supplied samples (operating samples only)."""
    from awe_atlas.awe.pumping_cycle import cycle_performance
    r = cycle_performance(params, v_w, rho)
    op = r["P_cycle_W"] > 0
    if not op.any():
        return pd.DataFrame()
    Eo, Ei = r["E_out_mech_J"][op], r["E_in_mech_J"][op]
    gen_loss = (1 - params.eta_g) * Eo
    mot_loss = Ei * (1 / params.eta_m - 1)
    net = params.eta_g * Eo - Ei / params.eta_m
    tot = Eo.sum()
    rows = [("reel-out mechanical energy", Eo.sum()), ("generator/drivetrain loss", -gen_loss.sum()),
            ("retraction mechanical energy", -Ei.sum()), ("motor/drivetrain loss (retraction)", -mot_loss.sum()),
            ("net electrical cycle energy", net.sum())]
    return pd.DataFrame([{"component": k, "share_of_reel_out": v / tot} for k, v in rows])


def theoretical_bounds(rho, v_w, params: CycleParams) -> dict:
    return {"wind_power_density_Wm2": wind_power_density(rho, v_w),
            "loyd_bound_W": loyd_crosswind_power_upper_bound(rho, v_w, params.S, params.cl_o, params.cd_o)}
