"""E3 engine.

The kite model (pumping-cycle power table of one configuration) is held FIXED. Only the vertical wind profile fed to
it changes. Every input is anchored to the same ERA5 100 m wind, so differences come from the vertical extrapolation:

  ERA5 direct          vector-linear interpolation of ERA5 winds (10 m, 100 m and valid pressure levels)
  Power law 1/7        U(z) = U100 (z/100)^(1/7)
  Stability power law  one exponent per stability class (fitted on the ERA5 PINN training split)
  NN (no physics)      the ablation network
  ERA5 PINN            the physics-informed network

ERA5 direct is the REFERENCE, not the truth: it is an interpolation of reanalysis levels ~200 m apart near the
surface. Independent truth is IGRA (experiment E1). Air density is the same for all inputs (ERA5 surface density,
isothermal height decay), so it cannot cause differences between inputs.
Outputs are sampled-period figures (the ERA5 sample covers 4 months x 8 days x 7 three-hourly slots, no 21 UTC): they
rank sites and inputs; they are not annual energy yields.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from awe_atlas.awe.configurations import load_configurations
from awe_atlas.awe.pumping_cycle import CycleParams, interpolate_power, power_table
from awe_atlas.era5pinn.dataset import FEATURES, G0, KAPPA_EXP
from awe_atlas.era5pinn.model import ERA5ProfilePINN
from awe_atlas.utils.configuration import output_dir

MODES = ["ERA5 direct", "Power law 1/7", "Stability power law", "NN (no physics)", "ERA5 PINN"]
REF = "ERA5 direct"
R_AIR = 287.05
MIN_U100 = 3.0  # training domain of the networks (see dataset.build_samples)


def profile_inputs(A: dict, it, iy, ix) -> dict:
    """Features and raw columns for given (time, lat, lon) index arrays (same definitions as dataset.build_samples)."""
    sel = lambda k: A[k][it, iy, ix].astype("f8")  # noqa: E731
    u100, v100 = sel("u100"), sel("v100")
    s100 = np.hypot(u100, v100)
    zs, sp, t2m, blh, fsr = sel("zs"), sel("sp"), sel("t2m"), sel("blh"), sel("fsr")
    lat, lon = A["lat"][iy], A["lon"][ix]
    plev = A["plev_hpa"]
    h = (A["z"][it, :, iy, ix].astype("f8") - zs[:, None]) / G0
    T, U, V = (A[k][it, :, iy, ix].astype("f8") for k in ("t", "u", "v"))
    valid = (h > 5) & (plev[None, :] * 100.0 < sp[:, None]) & (h <= 1000.0)
    th2 = t2m * (100000.0 / sp) ** KAPPA_EXP
    thl = T * (1000.0 / plev[None, :]) ** KAPPA_EXP
    dist = np.where(valid, np.abs(h - 300.0), np.inf)
    j = np.argmin(dist, axis=1)
    r = np.arange(len(it))
    has_ref = np.isfinite(dist[r, j])
    dthdz = np.where(has_ref, (thl[r, j] - th2) / np.maximum(h[r, j] - 2.0, 1.0) * 1000.0, np.nan)
    times = A["time"][it].astype("datetime64[m]")
    hour_utc = (times - times.astype("datetime64[D]")).astype(int) / 60.0
    solar = (hour_utc + lon / 15.0) % 24.0
    doy = (times.astype("datetime64[D]") - times.astype("datetime64[Y]")).astype(int) + 1
    ok = (s100 >= MIN_U100) & has_ref & np.isfinite(blh) & (valid.sum(1) >= 2)
    F = np.column_stack([lat, lon, zs / G0 / 1000.0, np.log10(np.maximum(fsr, 1e-4)), np.log(np.maximum(blh, 20.0)),
                         dthdz, np.sin(2 * np.pi * solar / 24), np.cos(2 * np.pi * solar / 24),
                         np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
                         np.log(np.maximum(s100, 1e-3))])
    # ERA5 vector points for the reference: 10 m, 100 m, and every above-ground pressure level (no 1000 m cap)
    vref = (h > 5) & (plev[None, :] * 100.0 < sp[:, None])
    Hp = np.concatenate([np.full((len(it), 1), 10.0), np.full((len(it), 1), 100.0), np.where(vref, h, np.nan)], axis=1)
    Up = np.concatenate([sel("u10")[:, None], u100[:, None], np.where(vref, U, np.nan)], axis=1)
    Vp = np.concatenate([sel("v10")[:, None], v100[:, None], np.where(vref, V, np.nan)], axis=1)
    rho0 = sp / (R_AIR * t2m)
    return dict(F=F, s100=s100, ok=ok, dthdz=dthdz, Hp=Hp, Up=Up, Vp=Vp, rho0=rho0, t2m=t2m)


def era5_direct(P: dict, alts) -> np.ndarray:
    """Vector-linear interpolation of ERA5 winds to each altitude. -> (n, na) speed [m/s] (NaN if not bracketed)."""
    H, U, V = P["Hp"], P["Up"], P["Vp"]
    n = H.shape[0]
    out = np.full((n, len(alts)), np.nan)
    r = np.arange(n)
    for k, a in enumerate(alts):
        lo = np.where(H <= a, H, -np.inf)
        hi = np.where(H > a, H, np.inf)
        il, ih = np.argmax(lo, axis=1), np.argmin(hi, axis=1)
        hl, hh = H[r, il], H[r, ih]
        good = np.isfinite(lo[r, il]) & np.isfinite(hi[r, ih])
        w = np.where(good, (a - hl) / np.where(good, hh - hl, 1.0), 0.0)
        u = U[r, il] + w * (U[r, ih] - U[r, il])
        v = V[r, il] + w * (V[r, ih] - V[r, il])
        out[:, k] = np.where(good, np.hypot(u, v), np.nan)
    return out


def network_speed(model, P: dict, alts) -> np.ndarray:
    """Speed from a (PINN / NN) ratio model; outside its training domain (U100 < 3 m/s etc.) use the 1/7 law."""
    n, na = len(P["s100"]), len(alts)
    out = np.empty((n, na))
    for k, a in enumerate(alts):
        pl = P["s100"] * (a / 100.0) ** (1 / 7)
        if P["ok"].any():
            rp, rq = model.predict(P["F"][P["ok"]], np.full(int(P["ok"].sum()), float(a)))
            pl = pl.copy()
            pl[P["ok"]] = P["s100"][P["ok"]] * np.hypot(rp, rq)
        out[:, k] = pl
    return out


def build_speeds(P: dict, alts, pinn, nn, alphas: dict) -> dict:
    s100 = P["s100"][:, None]
    z = np.asarray(alts, float)[None, :] / 100.0
    cls = np.digitize(P["dthdz"], [-2.0, 2.0])
    a_map = np.array([alphas["unstable"], alphas["neutral"], alphas["stable"]])
    a_st = np.where(np.isfinite(P["dthdz"]), a_map[cls], 1 / 7)[:, None]
    return {"ERA5 direct": era5_direct(P, alts), "Power law 1/7": s100 * z ** (1 / 7),
            "Stability power law": s100 * z ** a_st, "NN (no physics)": network_speed(nn, P, alts),
            "ERA5 PINN": network_speed(pinn, P, alts)}


@dataclass
class E3Result:
    config_id: str
    altitudes: np.ndarray
    cells: pd.DataFrame            # lat, lon, i_lat, i_lon
    power_w: np.ndarray            # (mode, alt, cell, time) mean electrical cycle power [W]
    wind_ms: np.ndarray            # (mode, alt, cell) time-mean wind
    times: np.ndarray
    meta: dict
    fb_power_sum: np.ndarray | None = None   # (mode, alt, cell) power summed over the cell-times where the networks fell back to the 1/7 law
    fb_count: np.ndarray | None = None       # (cell,) number of such cell-times


def altitude_grid(cfg, step=50.0):
    v = cfg.values()
    return np.arange(float(v["min_altitude_m"]), float(v["max_altitude_m"]) + 1e-6, step)


def run(arrays: list[dict], config_id: str = "e4-tud-20kw-25m2", stride: int = 2, alt_step: float = 50.0,
        pinn_name: str = "era5_pinn", nn_name: str = "era5_nn_nophysics", verbose: bool = True, cell_mask=None) -> E3Result:
    """cell_mask: optional function (lat, lon) -> boolean array; only cells where it is True are computed (used to clip the atlas to India)."""
    cfg = load_configurations()[config_id]
    miss = cfg.missing_required()
    if miss:
        raise ValueError(f"configuration {config_id} incomplete: {miss}")
    pinn, nn = ERA5ProfilePINN.load(pinn_name), ERA5ProfilePINN.load(nn_name)
    alphas = pinn.meta["summary"]["stability_power_law_alphas"]
    alts_all = altitude_grid(cfg, alt_step)
    wind_grid = np.arange(0.0, 35.01, 0.5)
    rho_grid = np.array([0.55, 0.7, 0.85, 1.0, 1.15, 1.3])
    tables, alts = [], []
    for a in alts_all:
        try:
            p = CycleParams.from_config(cfg, operating_altitude_m=float(a))
        except ValueError:
            continue
        tables.append(power_table(p, wind_grid, rho_grid))
        alts.append(a)
    alts = np.array(alts)
    if len(alts) == 0:
        raise ValueError("no feasible altitude for this configuration")

    A0 = arrays[0]
    iy_all = np.arange(0, len(A0["lat"]), stride)
    ix_all = np.arange(0, len(A0["lon"]), stride)
    IY, IX = [g.ravel() for g in np.meshgrid(iy_all, ix_all, indexing="ij")]
    n_before_mask = len(IY)
    if cell_mask is not None:
        m = np.asarray(cell_mask(A0["lat"][IY], A0["lon"][IX]), bool)
        if not m.any():
            raise ValueError("cell_mask removed every cell")
        IY, IX = IY[m], IX[m]
    nc = len(IY)
    nt_total = sum(len(A["time"]) for A in arrays)
    P_w = np.zeros((len(MODES), len(alts), nc, nt_total), dtype="f4")
    Wsum = np.zeros((len(MODES), len(alts), nc))
    fb_sum = np.zeros((len(MODES), len(alts), nc))
    fb_cnt = np.zeros(nc)
    times, t0 = [], 0
    fallback = []
    ref_cover = np.zeros((nc, len(alts)))
    for A in arrays:
        if not (np.array_equal(A["lat"], A0["lat"]) and np.array_equal(A["lon"], A0["lon"])):
            raise ValueError("years have different grids")
        for t in range(len(A["time"])):
            it = np.full(nc, t)
            P = profile_inputs(A, it, IY, IX)
            fallback.append(1.0 - P["ok"].mean())
            speeds = build_speeds(P, alts, pinn, nn, alphas)
            refmiss = ~np.isfinite(speeds[REF])          # no ERA5 level above this altitude (high terrain) -> all inputs 0
            ref_cover += ~refmiss
            rho_h = P["rho0"][:, None] * np.exp(-alts[None, :] * G0 / (R_AIR * P["t2m"][:, None]))
            for m, mode in enumerate(MODES):
                v = np.where(refmiss, np.nan, speeds[mode])
                for k in range(len(alts)):
                    pw = interpolate_power(tables[k], np.where(np.isfinite(v[:, k]), v[:, k], 0.0), rho_h[:, k])
                    P_w[m, k, :, t0 + t] = np.where(np.isfinite(pw) & np.isfinite(v[:, k]), pw, 0.0)
                Wsum[m] += np.nan_to_num(v).T
            bad = ~P["ok"]                                  # cell-times where the networks use the 1/7 law instead
            fb_cnt += bad
            fb_sum += P_w[:, :, :, t0 + t] * bad[None, None, :]
            if verbose and t % 30 == 0:
                print(f"  E3 time step {t0 + t + 1}/{nt_total}")
        times.append(A["time"])
        t0 += len(A["time"])
    coverage = ref_cover / nt_total
    keep = coverage.min(axis=1) >= 0.9                   # cells where the ERA5 reference exists at every altitude >=90% of the time
    if not keep.any():
        raise ValueError("no cell has ERA5 levels above the highest operating altitude")
    miss_frac = float(1.0 - coverage[keep].mean())
    P_w, Wsum, fb_sum, fb_cnt = P_w[:, :, keep, :], Wsum[:, :, keep], fb_sum[:, :, keep], fb_cnt[keep]
    cells = pd.DataFrame({"lat": A0["lat"][IY], "lon": A0["lon"][IX], "i_lat": IY, "i_lon": IX})[keep].reset_index(drop=True)
    ev = cfg.evidence_summary()
    meta = {"config_id": config_id, "rated_power_W": float(cfg.values()["rated_power_W"]), "evidence": ev,
            "uses_assumptions": bool(cfg.uses_assumptions), "altitudes_m": alts.tolist(), "stride": stride,
            "n_cells": int(keep.sum()), "n_cells_total": int(nc), "n_cells_before_mask": int(n_before_mask), "clipped_to_boundary": cell_mask is not None, "n_cells_excluded_no_reference": int(nc - keep.sum()),
            "reference_missing_fraction_in_kept_cells": miss_frac, "n_times": int(nt_total), "network_fallback_fraction": float(np.mean(fallback)),
            "stability_alphas": alphas}
    return E3Result(config_id, alts, cells, P_w, Wsum / nt_total, np.concatenate(times), meta, fb_sum, fb_cnt)


# ------------------------------------------------------------------ analysis
def energy_fields(res: E3Result, time_mask=None) -> dict:
    """Mean power per (mode, alt, cell) and the best-altitude field."""
    P = res.power_w if time_mask is None else res.power_w[..., time_mask]
    mp = P.mean(-1)                                   # (mode, alt, cell)
    best = mp.max(1)                                  # (mode, cell)
    alt_best = res.altitudes[mp.argmax(1)]
    return {"mean_power_w": mp, "best_power_w": best, "best_alt_m": alt_best}


def _topset(x, q):
    k = max(1, int(round(len(x) * q)))
    s = np.zeros(len(x), bool)
    s[np.argsort(-x)[:k]] = True
    return s


def compare_to_reference(res: E3Result, tops=(0.05, 0.10, 0.20)) -> pd.DataFrame:
    from scipy.stats import kendalltau, spearmanr
    f = energy_fields(res)
    rated = res.meta["rated_power_W"]
    ref = f["best_power_w"][MODES.index(REF)]
    rows = []
    for m, mode in enumerate(MODES):
        x = f["best_power_w"][m]
        row = {"input": mode, "mean_CF_pct": 100 * x.mean() / rated,
               "mean_bias_pct_vs_ref": 100 * (x.mean() - ref.mean()) / max(ref.mean(), 1e-9),
               "rmse_CF_pct": 100 * np.sqrt(np.mean((x - ref) ** 2)) / rated,
               "spearman": float(spearmanr(x, ref)[0]) if m else 1.0, "kendall_tau": float(kendalltau(x, ref)[0]) if m else 1.0,
               "opt_alt_mean_abs_diff_m": float(np.mean(np.abs(f["best_alt_m"][m] - f["best_alt_m"][0]))),
               "opt_alt_same_pct": float(100 * np.mean(f["best_alt_m"][m] == f["best_alt_m"][0]))}
        for q in tops:
            a, b = _topset(x, q), _topset(ref, q)
            row[f"top{int(q * 100)}pct_overlap"] = float((a & b).sum() / max(b.sum(), 1))
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_rank_stability(res: E3Result, q=0.10, n_boot=200, seed=0) -> dict:
    """Cluster bootstrap over calendar days: P(cell in top q) per input and across inputs."""
    rng = np.random.default_rng(seed)
    days = res.times.astype("datetime64[D]")
    ud, inv = np.unique(days, return_inverse=True)
    nm, na, nc, _ = res.power_w.shape
    D = np.zeros((nm, na, nc, len(ud)), dtype="f8")
    cnt = np.bincount(inv, minlength=len(ud))
    for d in range(len(ud)):
        D[..., d] = res.power_w[..., inv == d].sum(-1)
    p_top = np.zeros((nm, nc))
    all_in = np.zeros(nc)
    jacc = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ud), len(ud))
        mp = D[..., pick].sum(-1) / cnt[pick].sum()
        best = mp.max(1)
        tops = np.array([_topset(best[m], q) for m in range(nm)])
        p_top += tops
        all_in += tops.all(0)
        u, i = tops.any(0).sum(), tops.all(0).sum()
        jacc.append(i / max(u, 1))
    return {"p_in_top": p_top / n_boot, "p_in_top_all_inputs": all_in / n_boot, "jaccard_all_inputs_mean": float(np.mean(jacc)),
            "jaccard_all_inputs_sd": float(np.std(jacc)), "top_fraction": q, "n_days": int(len(ud))}


def save_outputs(res: E3Result, name: str | None = None) -> dict:
    d = output_dir() / "e3" / (name or res.config_id)
    d.mkdir(parents=True, exist_ok=True)
    f = energy_fields(res)
    cmp_ = compare_to_reference(res)
    bs = bootstrap_rank_stability(res)
    rated = res.meta["rated_power_W"]
    cells = res.cells.copy()
    for m, mode in enumerate(MODES):
        key = mode.replace(" ", "_").replace("/", "").replace("(", "").replace(")", "")
        cells[f"CF_{key}"] = f["best_power_w"][m] / rated
        cells[f"alt_{key}"] = f["best_alt_m"][m]
        cells[f"ptop_{key}"] = bs["p_in_top"][m]
    cells["ptop_all_inputs"] = bs["p_in_top_all_inputs"]
    cells.to_csv(d / "cell_results.csv", index=False)
    cmp_.to_csv(d / "input_comparison.csv", index=False)
    # mean power by altitude (national mean) and by UTC time slot
    alt_tbl = pd.DataFrame(f["mean_power_w"].mean(-1) / rated * 100, index=MODES, columns=[f"{a:.0f} m" for a in res.altitudes])
    alt_tbl.to_csv(d / "capacity_factor_by_altitude_pct.csv")
    summary = {**res.meta, "bootstrap": {k: v for k, v in bs.items() if not isinstance(v, np.ndarray)},
               "comparison": cmp_.round(4).to_dict(orient="records")}
    (d / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return {"dir": d, "comparison": cmp_, "bootstrap": bs, "altitude_table": alt_tbl, "summary": summary}
