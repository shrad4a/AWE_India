"""India AWE atlas: modelled pumping-kite energy for every NIWE 500 m grid point.

For each grid point and candidate operating height h:
    wind distribution at h : Weibull(k, A_h) with A_h = A_150 * r(h)      (k assumed height-invariant)
    air density at h       : rho_h = rho_150 * exp(-(h - 150) / 8500 m)
    annual energy          : E(h) = 8766 h * sum_i P_cycle(v_i, rho_h) * f_i ,  f_i Weibull bin probabilities
r(h) = U(h)/U(150) comes from a profile model (the trained PINN, or a power-law baseline). At h = 150 m,
r = 1 and the result uses NIWE alone (no profile model involved).
The best height per point is the h maximising E(h). Results are MODELLED energy (not measured).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from awe_atlas.awe.configurations import load_configurations
from awe_atlas.awe.pumping_cycle import CycleParams, interpolate_power, power_table
from awe_atlas.niwe.reader import iter_chunks
from awe_atlas.utils.configuration import output_dir
from awe_atlas.utils.provenance import register_experiment, utcnow_iso

V_EDGES = np.arange(0.0, 40.5, 0.5)
V_MID = 0.5 * (V_EDGES[1:] + V_EDGES[:-1])
HOURS = 8766.0


def weibull_bin_probs(k, A):
    """(n, nbins) probabilities of each 0.5 m/s speed bin; remainder above 40 m/s ignored (negligible)."""
    k = np.asarray(k, float)[:, None]
    A = np.asarray(A, float)[:, None]
    cdf = 1.0 - np.exp(-(V_EDGES[None, :] / A) ** k)
    return np.diff(cdf, axis=1)


class PowerLawProfile:
    """Baseline profile r(z) = (z/150)^alpha."""

    def __init__(self, alpha: float = 1 / 7, name: str | None = None):
        self.alpha = alpha
        self.name = name or f"power law alpha={alpha:.3f}"

    def ratio(self, lat, lon, elev_m, z):
        return (np.asarray(z, float) / 150.0) ** self.alpha * np.ones_like(np.asarray(lat, float))


def compute_atlas(awe_config_id: str = "demo-assumed-25m2", heights=(150, 200, 250, 300, 400, 500),
                  profile=None, niwe_file: Path | None = None, cell_deg: float = 0.1,
                  progress=None) -> dict:
    """Run over the whole NIWE file in chunks. Writes per-cell aggregates + a top-sites table."""
    cfg = load_configurations()[awe_config_id]
    if cfg.missing_required():
        raise ValueError(f"AWE configuration incomplete: {cfg.missing_required()}")
    hmin, hmax = float(cfg.value("min_altitude_m")), float(cfg.value("max_altitude_m"))
    heights = [float(h) for h in heights if hmin <= h <= hmax]
    if not heights:
        raise ValueError(f"no requested height within the configuration's altitude limits [{hmin}, {hmax}] m")
    if any(h != 150 for h in heights) and profile is None:
        raise ValueError("heights other than 150 m need a profile model (train the PINN or choose the baseline)")
    rho_grid = np.round(np.arange(0.80, 1.36, 0.05), 3)
    tables = {h: power_table(CycleParams.from_config(cfg, operating_altitude_m=h), V_MID, rho_grid, n_grid=40) for h in heights}
    p_rated = float(cfg.value("rated_power_W"))
    cut_in, cut_out = float(cfg.value("cut_in_wind_ms")), float(cfg.value("cut_out_wind_ms"))
    op_bin = (V_MID >= cut_in) & (V_MID <= cut_out)

    cells, tops, n_total = {}, [], 0
    for ci, ch in enumerate(iter_chunks(niwe_file)):
        n = len(ch)
        n_total += n
        E = np.zeros((n, len(heights)))
        OP = np.zeros((n, len(heights)))
        for j, h in enumerate(heights):
            r = np.ones(n) if h == 150 else np.asarray(profile.ratio(ch["lat"].to_numpy(), ch["lon"].to_numpy(),
                                                                     ch["elev_m"].fillna(0).to_numpy(), np.full(n, h)))
            A_h = ch["A"].to_numpy() * r
            rho_h = np.clip(ch["density"].to_numpy() * np.exp(-(h - 150.0) / 8500.0), rho_grid[0], rho_grid[-1])
            f = weibull_bin_probs(ch["k"].to_numpy(), A_h)
            P = interpolate_power(tables[h], np.broadcast_to(V_MID, f.shape), np.broadcast_to(rho_h[:, None], f.shape))
            P = np.where(np.isfinite(P), P, 0.0)
            E[:, j] = HOURS * (P * f).sum(axis=1) / 1000.0  # kWh/yr
            OP[:, j] = (f * op_bin[None, :] * (P > 0)).sum(axis=1)
        jb = np.argmax(E, axis=1)
        res = pd.DataFrame({"lat": ch["lat"].to_numpy(), "lon": ch["lon"].to_numpy(), "speed150": ch["speed"].to_numpy(),
                            "k": ch["k"].to_numpy(), "A150": ch["A"].to_numpy(),
                            "best_height_m": np.asarray(heights)[jb], "E_best_kWh": E[np.arange(n), jb],
                            "E150_kWh": E[:, heights.index(150.0)] if 150.0 in heights else np.nan,
                            "op_fraction": OP[np.arange(n), jb]})
        res["capacity_factor"] = res["E_best_kWh"] * 1000 / (p_rated * HOURS)
        for j, h in enumerate(heights):
            res[f"E_{int(h)}m_kWh"] = E[:, j]
        # aggregate to map cells
        res["cell_lat"] = np.round(res["lat"] / cell_deg) * cell_deg
        res["cell_lon"] = np.round(res["lon"] / cell_deg) * cell_deg
        agg = res.groupby(["cell_lat", "cell_lon"]).agg(n=("E_best_kWh", "size"), E_mean=("E_best_kWh", "mean"),
                                                         E_max=("E_best_kWh", "max"), speed150_mean=("speed150", "mean"),
                                                         best_h_median=("best_height_m", "median"))
        for key, row in agg.iterrows():
            c = cells.get(key)
            if c is None:
                cells[key] = row.to_dict()
            else:
                tot = c["n"] + row["n"]
                for m in ("E_mean", "speed150_mean", "best_h_median"):
                    c[m] = (c[m] * c["n"] + row[m] * row["n"]) / tot
                c["E_max"] = max(c["E_max"], row["E_max"])
                c["n"] = tot
        tops.append(res.nlargest(2000, "E_best_kWh"))
        if progress:
            progress(ci, n_total)
    cell_df = pd.DataFrame([{"cell_lat": k[0], "cell_lon": k[1], **v} for k, v in cells.items()])
    top_df = pd.concat(tops).nlargest(2000, "E_best_kWh").reset_index(drop=True)
    meta = {"awe_config_id": awe_config_id, "uses_assumed_parameters": cfg.uses_assumptions, "heights_m": heights,
            "profile_model": getattr(profile, "name", "none (150 m only)"), "rows_processed": n_total,
            "cell_deg": cell_deg, "generated_utc": utcnow_iso(),
            "method": "Weibull(k, A*r(h)) x pumping-cycle power curve; rho scaled with 8.5 km scale height",
            "quantity": "modelled AWE cycle energy (kWh/yr), not measured"}
    eid = register_experiment("niwe_atlas", meta)
    d = output_dir() / "atlas" / eid
    d.mkdir(parents=True, exist_ok=True)
    cell_df.to_csv(d / "cells.csv.gz", index=False)
    top_df.to_csv(d / "top_sites.csv", index=False)
    (d / "meta.json").write_text(json.dumps({**meta, "experiment_id": eid}, indent=2))
    (output_dir() / "atlas" / "LATEST").write_text(eid)
    return {"experiment_id": eid, "dir": d, "cells": cell_df, "top": top_df, "meta": meta}


def load_latest() -> dict | None:
    p = output_dir() / "atlas" / "LATEST"
    if not p.exists():
        return None
    d = output_dir() / "atlas" / p.read_text().strip()
    if not d.exists():
        return None
    return {"dir": d, "cells": pd.read_csv(d / "cells.csv.gz"), "top": pd.read_csv(d / "top_sites.csv"),
            "meta": json.loads((d / "meta.json").read_text())}
