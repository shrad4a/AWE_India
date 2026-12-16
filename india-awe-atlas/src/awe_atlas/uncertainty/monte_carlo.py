"""Monte Carlo propagation of parameter and wind-data uncertainty to modelled energy.

Output metric per sample: long-term mean annual energy E = mean(P_cycle over valid steps) x 8766 h,
in kWh — the expected annual value under the sampled parameters. This is MODEL/PARAMETER uncertainty;
interannual variability is reported separately (altitude/energy modules) and the two are not combined.

Exceedance convention (stated with every output):
  P90 = value exceeded by 90 % of samples (10th percentile);  P50 = median;  P10 = 90th percentile.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from awe_atlas.awe.configurations import AWEConfiguration
from awe_atlas.awe.pumping_cycle import CycleParams, interpolate_power, power_table
from awe_atlas.uncertainty.propagation import describe, sample

HOURS_PER_YEAR = 8766.0


def draw_parameters(cfg: AWEConfiguration, n: int, seed: int, wind_scale_spec: dict | None) -> tuple[pd.DataFrame, list[str]]:
    rng = np.random.default_rng(seed)
    draws, fixed = {}, []
    for k, rec in cfg.parameters.items():
        if rec.get("value") is None:
            continue
        if rec.get("uncertainty"):
            draws[k] = sample(rec["uncertainty"], rec["value"], n, rng)
        else:
            fixed.append(k)
    if wind_scale_spec:
        draws["wind_speed_scale"] = sample(wind_scale_spec, 1.0, n, rng)
    return pd.DataFrame(draws), fixed


def run(cfg: AWEConfiguration, speed: pd.Series, density, altitude_m: float, n: int = 300, seed: int = 42,
        wind_scale_spec: dict | None = None, wind_grid=None, density_grid=None) -> dict:
    wind_grid = np.arange(0, 40.5, 0.5) if wind_grid is None else wind_grid
    density_grid = np.arange(0.8, 1.41, 0.1) if density_grid is None else density_grid
    X, fixed = draw_parameters(cfg, n, seed, wind_scale_spec)
    v = speed.to_numpy(float)
    rho = density.reindex(speed.index).to_numpy(float) if isinstance(density, pd.Series) else np.full(v.shape, float(density))
    ok = np.isfinite(v) & np.isfinite(rho)
    v, rho = v[ok], rho[ok]
    E = np.empty(n)
    for i in range(n):
        overrides = {k: float(X.at[i, k]) for k in X.columns if k != "wind_speed_scale"}
        p = CycleParams.from_config(cfg, operating_altitude_m=altitude_m, **overrides)
        tab = power_table(p, wind_grid, density_grid, n_grid=40)
        scale = float(X.at[i, "wind_speed_scale"]) if "wind_speed_scale" in X else 1.0
        vs = v * scale
        P = interpolate_power(tab, vs, rho)
        P = np.where((vs >= p.v_cut_in) & (vs <= p.v_cut_out) & np.isfinite(P), np.maximum(P, 0.0), 0.0)
        E[i] = P.mean() * HOURS_PER_YEAR / 1000.0
    X["annual_energy_kWh"] = E
    q = np.quantile(E, [0.1, 0.5, 0.9])
    return {"samples": X, "fixed_parameters": fixed, "n_samples": n, "seed": seed, "n_time_steps": int(ok.sum()),
            "distributions": {k: describe(cfg.parameters[k].get("uncertainty")) for k in X.columns if k in cfg.parameters},
            "wind_speed_scale": describe(wind_scale_spec),
            "summary": {"mean_kWh": float(E.mean()), "sd_kWh": float(E.std(ddof=1)), "P90_kWh": float(q[0]),
                        "P50_kWh": float(q[1]), "P10_kWh": float(q[2])},
            "convention": "P90 = exceeded by 90 % of Monte Carlo samples (10th percentile); P50 median; P10 = 90th percentile. "
                          "Represents parameter + wind-scale uncertainty only; interannual variability excluded.",
            "altitude_m": altitude_m}


def ranking_stability(site_samples: dict[str, np.ndarray]) -> pd.DataFrame:
    """Given per-site energy samples generated with COMMON parameter draws (same seed), return the
    probability of each site holding each rank (1 = highest energy)."""
    names = list(site_samples)
    M = np.vstack([site_samples[k] for k in names])  # sites x samples
    ranks = (-M).argsort(axis=0).argsort(axis=0) + 1
    out = pd.DataFrame({f"P(rank={r})": (ranks == r).mean(axis=1) for r in range(1, len(names) + 1)}, index=names)
    out["median_rank"] = np.median(ranks, axis=1)
    return out
