"""E1: how does ERA5 at 150 m above ground compare with the NIWE 150 m wind atlas?

What is compared, and what is NOT.
  NIWE   long-term climatology on a 500 m grid, 150 m AGL, from meso-micro (WRF-type) modelling. Annual-mean based. It
         is a model, not a measurement.
  ERA5   0.25 degree reanalysis, here only a SAMPLE: 4 months (Jan, Apr, Aug, Nov) x 8 days x 7 three-hourly slots (no
         21 UTC). ERA5 wind at 150 m AGL is interpolated between the 100 m wind and the pressure levels above it.
Because ERA5 covers four sample months, raw annual means are NOT compared. ERA5 is reduced to a season-weighted mean
(Jan = Dec-Feb 90 d, Apr = Mar-May 92 d, Aug = Jun-Sep 122 d, Nov = Oct-Nov 61 d) and NIWE is averaged onto the ERA5
grid. Judge the SPATIAL PATTERN (rank correlation) first; the level (bias) second, because the season weighting, the
missing night slot and 0.25 degree terrain smoothing all move the level.
Confidence intervals: bootstrap over calendar days (resampled within month) on the ERA5 side only. NIWE is a fixed field
and has no sampling uncertainty here, but it has its own, unquantified, model error.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from awe_atlas.e3 import engine
from awe_atlas.e3.heldout import SEASON_DAYS, weights_for
from awe_atlas.era5pinn.validate import REGIONS
from awe_atlas.niwe import reader
from awe_atlas.utils.configuration import output_dir

ALT = 150.0


def _grid_index(lat, lon, glat, glon):
    dy, dx = glat[1] - glat[0], glon[1] - glon[0]
    iy = np.rint((lat - glat[0]) / dy).astype(int)
    ix = np.rint((lon - glon[0]) / dx).astype(int)
    ok = (iy >= 0) & (iy < len(glat)) & (ix >= 0) & (ix < len(glon))
    return iy, ix, ok


def niwe_on_grid(glat, glon, niwe_file: Path | None = None, verbose=True, cache: bool = True) -> pd.DataFrame:
    """Average the NIWE points inside each ERA5 grid cell. One chunked pass over the file; the result is cached."""
    d = output_dir() / "e1"
    d.mkdir(parents=True, exist_ok=True)
    cp = d / "niwe_on_era5_grid.csv.gz"
    if cache and cp.exists():
        return pd.read_csv(cp)
    ny, nx = len(glat), len(glon)
    n = np.zeros(ny * nx)
    acc = {k: np.zeros(ny * nx) for k in ("speed", "speed2", "wpd", "density", "elev", "k", "A")}
    total = 0
    for i, ch in enumerate(reader.iter_chunks(niwe_file)):
        iy, ix, ok = _grid_index(ch["lat"].to_numpy(), ch["lon"].to_numpy(), glat, glon)
        flat = (iy * nx + ix)[ok]
        c = ch[ok]
        n += np.bincount(flat, minlength=ny * nx)
        v = c["speed"].to_numpy()
        acc["speed"] += np.bincount(flat, v, ny * nx)
        acc["speed2"] += np.bincount(flat, v * v, ny * nx)
        for key, col in (("wpd", "wpd"), ("density", "density"), ("elev", "elev_m"), ("k", "k"), ("A", "A")):
            if col in c:
                acc[key] += np.bincount(flat, np.nan_to_num(c[col].to_numpy()), ny * nx)
        total += len(ch)
        if verbose and i % 10 == 0:
            print(f"  NIWE chunk {i + 1}: {total:,} points read")
    has = n > 0
    sel = np.where(has)[0]
    out = pd.DataFrame({"iy": sel // nx, "ix": sel % nx, "n_niwe": n[sel]})
    out["lat"], out["lon"] = glat[out.iy], glon[out.ix]
    out["niwe_speed"] = acc["speed"][sel] / n[sel]
    out["niwe_speed_sd_within_cell"] = np.sqrt(np.maximum(acc["speed2"][sel] / n[sel] - out["niwe_speed"] ** 2, 0))
    for key, name in (("wpd", "niwe_wpd"), ("density", "niwe_density"), ("elev", "niwe_elev_m"), ("k", "niwe_k"), ("A", "niwe_A")):
        out[name] = acc[key][sel] / n[sel]
    if (out["niwe_wpd"] == 0).all():
        out["niwe_wpd"] = np.nan
    if cache:
        out.to_csv(cp, index=False)
    return out


def era5_150m_daily(arrays: list[dict]):
    """ERA5 150 m wind speed and power density, summed per calendar day for every grid cell.
    Returns day index arrays and (nd, ncell) sums of U, rho U^3 / 2 and the count of valid slots."""
    A0 = arrays[0]
    ny, nx = len(A0["lat"]), len(A0["lon"])
    IY, IX = [g.ravel() for g in np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")]
    nc = len(IY)
    days, sU, sP, sN, month = {}, [], [], [], []
    for A in arrays:
        for t in range(len(A["time"])):
            P = engine.profile_inputs(A, np.full(nc, t), IY, IX)
            u = engine.era5_direct(P, [ALT])[:, 0]
            rho = P["rho0"] * np.exp(-ALT * engine.G0 / (engine.R_AIR * P["t2m"]))
            d = np.datetime64(A["time"][t], "D")
            if d not in days:
                days[d] = len(days)
                sU.append(np.zeros(nc)); sP.append(np.zeros(nc)); sN.append(np.zeros(nc))
                month.append(int(d.astype("datetime64[M]").astype(int) % 12 + 1))
            j = days[d]
            ok = np.isfinite(u)
            sU[j] += np.where(ok, u, 0.0)
            sP[j] += np.where(ok, 0.5 * rho * u ** 3, 0.0)
            sN[j] += ok
    return np.array(sU), np.array(sP), np.array(sN), np.array(month), IY, IX


def _field(sU, sP, sN, month, pick, w):
    """Season-weighted mean speed and power density per cell."""
    U = np.zeros(sU.shape[1]); Pw = np.zeros(sU.shape[1]); N = np.zeros(sU.shape[1])
    for m, wm in w.items():
        idx = np.where(month == m)[0] if pick is None else pick[month[pick] == m]
        n = np.maximum(sN[idx].sum(0), 1)
        U += wm * sU[idx].sum(0) / n
        Pw += wm * sP[idx].sum(0) / n
        N += sN[idx].sum(0)
    return U, Pw, N


def _stats(x, y):
    """x = ERA5, y = NIWE (cell vectors)."""
    rx, ry = rankdata(x), rankdata(y)
    slope = np.polyfit(y, x, 1)[0] if len(x) > 2 else np.nan
    return {"spearman": float(np.corrcoef(rx, ry)[0, 1]), "pearson": float(np.corrcoef(x, y)[0, 1]),
            "mean_era5": float(x.mean()), "mean_niwe": float(y.mean()), "ratio_era5_over_niwe": float(x.mean() / y.mean()),
            "bias": float((x - y).mean()), "rmse": float(np.sqrt(np.mean((x - y) ** 2))), "slope_era5_on_niwe": float(slope)}


def run_e1(years=("2024",), niwe_file: Path | None = None, min_niwe_points: int = 100, n_boot: int = 500, seed: int = 0,
           verbose: bool = True, arrays: list[dict] | None = None, niwe_grid: pd.DataFrame | None = None) -> dict:
    from awe_atlas.era5pinn import dataset as ds
    arrays = arrays or [ds.load_year(y) for y in years]
    A0 = arrays[0]
    if verbose:
        print("[E1] ERA5 150 m field ...")
    sU, sP, sN, month, IY, IX = era5_150m_daily(arrays)
    w = weights_for(np.unique(month))
    U0, P0, N0 = _field(sU, sP, sN, month, None, w)
    nx = len(A0["lon"])
    if niwe_grid is None:
        if verbose:
            print("[E1] aggregating the NIWE atlas onto the ERA5 grid (one pass, cached afterwards) ...")
        niwe_grid = niwe_on_grid(A0["lat"], A0["lon"], niwe_file, verbose=verbose)
    g = niwe_grid[niwe_grid.n_niwe >= min_niwe_points].copy()
    cell = (g.iy.to_numpy() * nx + g.ix.to_numpy()).astype(int)
    ok = (N0[cell] > 0) & np.isfinite(U0[cell]) & (U0[cell] > 0)
    g, cell = g[ok].reset_index(drop=True), cell[ok]
    g["era5_speed"], g["era5_wpd"] = U0[cell], P0[cell]
    zs = np.nanmean(A0["zs"], axis=0) / engine.G0                       # ERA5 orography [m]
    g["era5_elev_m"] = zs[g.iy.to_numpy(), g.ix.to_numpy()]
    g["speed_ratio"] = g.era5_speed / g.niwe_speed
    g["elev_diff_m"] = g.era5_elev_m - g.niwe_elev_m
    # point statistics + bootstrap
    rng = np.random.default_rng(seed)
    have_wpd = g["niwe_wpd"].notna().all() and (g["niwe_wpd"] > 0).all()

    def stats_for(U, Pw):
        out = {"speed": _stats(U[cell], g.niwe_speed.to_numpy())}
        if have_wpd:
            out["wpd"] = _stats(Pw[cell], g.niwe_wpd.to_numpy())
        return out
    point = stats_for(U0, P0)
    boots = {q: {k: [] for k in point[q]} for q in point}
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(np.where(month == m)[0], int((month == m).sum()), replace=True) for m in w])
        U, Pw, _ = _field(sU, sP, sN, month, pick, w)
        s = stats_for(U, Pw)
        for q in s:
            for k, v in s[q].items():
                boots[q][k].append(v)
    rows = []
    for q in point:
        for k, v in point[q].items():
            b = np.array(boots[q][k])
            rows.append({"quantity": q, "metric": k, "value": v, "ci_lo": float(np.percentile(b, 2.5)), "ci_hi": float(np.percentile(b, 97.5))})
    summ = pd.DataFrame(rows)
    # by region
    reg = []
    for name, (a, b, c, d) in REGIONS.items():
        m = ((g.lat >= a) & (g.lat < b) & (g.lon >= c) & (g.lon < d)).to_numpy()
        if m.sum() >= 20:
            st = _stats(g.era5_speed.to_numpy()[m], g.niwe_speed.to_numpy()[m])
            reg.append({"region": name, "n_cells": int(m.sum()), **st})
    m_all = np.zeros(len(g), bool)
    for a, b, c, d in REGIONS.values():
        m_all |= ((g.lat >= a) & (g.lat < b) & (g.lon >= c) & (g.lon < d)).to_numpy()
    if (~m_all).sum() >= 20:
        reg.append({"region": "Other covered cells", "n_cells": int((~m_all).sum()),
                    **_stats(g.era5_speed.to_numpy()[~m_all], g.niwe_speed.to_numpy()[~m_all])})
    regt = pd.DataFrame(reg)
    # does ERA5 terrain smoothing explain the level difference?
    diag = {"corr_ratio_vs_elev_diff": float(np.corrcoef(g.speed_ratio, g.elev_diff_m)[0, 1]),
            "mean_elev_diff_m": float(g.elev_diff_m.mean()),
            "niwe_within_cell_speed_sd_mean": float(g.niwe_speed_sd_within_cell.mean())}
    meta = {"years": [str(y) for y in years], "n_cells_compared": int(len(g)), "n_cells_niwe_on_grid": int(len(niwe_grid)),
            "min_niwe_points_per_cell": min_niwe_points, "season_weights": {int(k): float(v) for k, v in w.items()},
            "season_days": SEASON_DAYS, "n_days": int(len(month)), "n_boot": n_boot, "diagnostics": diag,
            "caveats": ["ERA5 is a 4-month sample, season-weighted; NIWE is an annual climatology (model output)",
                        "no 21 UTC slot in the ERA5 sample (night bias possible)",
                        "ERA5 0.25 deg smooths terrain; NIWE points are 500 m",
                        "NIWE file covers only the states in the supplied file (A to G): rows outside it are absent, not zero"]}
    d = output_dir() / "e1"
    d.mkdir(parents=True, exist_ok=True)
    g.to_csv(d / "cell_comparison.csv", index=False)
    summ.to_csv(d / "summary_metrics.csv", index=False)
    regt.to_csv(d / "by_region.csv", index=False)
    (d / "summary.json").write_text(json.dumps(meta, indent=2, default=str))
    return {"cells": g, "summary": summ, "regions": regt, "meta": meta, "dir": d}


def headline(r: dict) -> str:
    s = r["summary"]
    L = [f"E1 ERA5 (season-weighted, {r['meta']['n_days']} sampled days) vs NIWE 150 m on the ERA5 grid | {r['meta']['n_cells_compared']} cells | 95% day-bootstrap CI"]
    for q in s.quantity.unique():
        L.append(f" {q}:")
        for _, x in s[s.quantity == q].iterrows():
            L.append(f"   {x.metric:22s} {x.value:9.3f}  [{x.ci_lo:9.3f}, {x.ci_hi:9.3f}]")
    L.append(" by region (speed):")
    if len(r["regions"]):
        L.append(r["regions"][["region", "n_cells", "spearman", "ratio_era5_over_niwe", "bias"]].round(3).to_string(index=False))
    L.append(f" diagnostics: {r['meta']['diagnostics']}")
    return "\n".join(L)
