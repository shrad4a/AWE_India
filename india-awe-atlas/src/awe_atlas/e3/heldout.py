"""E3 on a held-out year, with annual weighting and bootstrap confidence intervals.

Why this exists. E3 feeds one fixed kite model with five wind inputs: ERA5 direct (reference), 1/7 power law, stability
power law, plain NN and the PINN. The two networks are trained on ERA5 profiles. If E3 is run on the SAME year they were
trained on, their numbers are partly in-sample. Here the networks are trained on `train_year` only and E3 is run on
`test_year` only (a year they have never seen), so the energy, best-altitude and ranking comparisons are held out.

Annual figures are INDICATIVE. The ERA5 sample holds 4 months x 8 days x 7 three-hourly slots (no 21 UTC). Each sampled
month stands for its season (Jan = Dec-Feb 90 d, Apr = Mar-May 92 d, Aug = Jun-Sep 122 d, Nov = Oct-Nov 61 d), so the
annual mean is the season-weighted mean of the four monthly means. Confidence intervals come from a bootstrap over
calendar days, resampled within each month so every season keeps its weight; the CI shows sampling uncertainty of the
days only, not the representativeness of the seasonal weights or of the missing 21 UTC slot.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from awe_atlas.e3 import engine
from awe_atlas.e3.engine import MODES, REF
from awe_atlas.utils.configuration import output_dir

SEASON_DAYS = {1: 90, 4: 92, 8: 122, 11: 61}      # sampled month -> days of the year it represents (sum 365)


def day_structure(res: engine.E3Result):
    """Per-day sums of power, plus the month of each day and the slot count per day."""
    days = res.times.astype("datetime64[D]")
    ud, inv = np.unique(days, return_inverse=True)
    nm, na, nc, _ = res.power_w.shape
    D = np.zeros((nm, na, nc, len(ud)))
    for d in range(len(ud)):
        D[..., d] = res.power_w[..., inv == d].sum(-1)
    cnt = np.bincount(inv, minlength=len(ud)).astype(float)
    month = ud.astype("datetime64[M]").astype(int) % 12 + 1
    return D, cnt, month


def weights_for(months_present) -> dict:
    w = {m: SEASON_DAYS.get(int(m), 0) for m in months_present}
    if sum(w.values()) == 0:
        w = {m: 1 for m in months_present}
    tot = float(sum(w.values()))
    return {m: v / tot for m, v in w.items()}


def weighted_mean_power(D, cnt, month, pick_days: np.ndarray | None, w: dict):
    """Season-weighted mean power (mode, alt, cell). pick_days: day indices (with repeats) or None for all days."""
    out = 0.0
    for m, wm in w.items():
        idx = np.where(month == m)[0] if pick_days is None else pick_days[month[pick_days] == m]
        out = out + wm * D[..., idx].sum(-1) / cnt[idx].sum()
    return out


def _topset(x, q):
    k = max(1, int(round(len(x) * q)))
    s = np.zeros(len(x), bool)
    s[np.argsort(-x)[:k]] = True
    return s


def metrics_from_mp(mp: np.ndarray, alts: np.ndarray, rated: float) -> dict:
    """mp (mode, alt, cell) -> flat dict of headline metrics per input."""
    best = mp.max(1)                                   # (mode, cell)
    abest = alts[mp.argmax(1)]
    ref_i = MODES.index(REF)
    ref, aref = best[ref_i], abest[ref_i]
    rr = rankdata(ref)
    top_ref = _topset(ref, 0.10)
    curve = mp.mean(2)                                  # (mode, alt) national mean
    out = {}
    for m, mode in enumerate(MODES):
        x = best[m]
        r = np.corrcoef(rankdata(x), rr)[0, 1] if m != ref_i else 1.0
        cm = curve[m]
        band = alts[cm >= 0.98 * cm.max()]
        out[mode] = {"mean_CF_pct": 100 * x.mean() / rated,
                     "bias_vs_ref_pct": 100 * (x.mean() - ref.mean()) / max(ref.mean(), 1e-9),
                     "spearman_vs_ref": float(r),
                     "top10_overlap": float((_topset(x, 0.10) & top_ref).sum() / max(top_ref.sum(), 1)),
                     "best_alt_same_pct": float(100 * np.mean(abest[m] == aref)),
                     "best_alt_mean_abs_diff_m": float(np.mean(np.abs(abest[m] - aref))),
                     "national_opt_alt_m": float(alts[cm.argmax()]),
                     "alt_band98_lo_m": float(band.min()), "alt_band98_hi_m": float(band.max())}
    return out


def summarise(res: engine.E3Result, n_boot: int = 500, seed: int = 0) -> dict:
    D, cnt, month, = day_structure(res)
    rated = res.meta["rated_power_W"]
    alts = res.altitudes
    w = weights_for(np.unique(month))
    rng = np.random.default_rng(seed)
    point = metrics_from_mp(weighted_mean_power(D, cnt, month, None, w), alts, rated)
    keys = list(next(iter(point.values())).keys())
    boot = {mode: {k: [] for k in keys} for mode in MODES}
    curve_b = []
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(np.where(month == m)[0], int((month == m).sum()), replace=True) for m in w])
        mp = weighted_mean_power(D, cnt, month, pick, w)
        met = metrics_from_mp(mp, alts, rated)
        for mode in MODES:
            for k in keys:
                boot[mode][k].append(met[mode][k])
        curve_b.append(100 * mp.mean(2) / rated)
    rows = []
    for mode in MODES:
        row = {"input": mode}
        for k in keys:
            b = np.array(boot[mode][k])
            row[k] = point[mode][k]
            row[k + "_lo"], row[k + "_hi"] = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
        rows.append(row)
    tab = pd.DataFrame(rows)
    mp0 = weighted_mean_power(D, cnt, month, None, w)
    cb = np.array(curve_b)                                 # (boot, mode, alt)
    curves = []
    for m, mode in enumerate(MODES):
        for k, a in enumerate(alts):
            curves.append({"input": mode, "altitude_m": a, "CF_pct": 100 * mp0[m, k].mean() / rated,
                           "CF_lo": float(np.percentile(cb[:, m, k], 2.5)), "CF_hi": float(np.percentile(cb[:, m, k], 97.5))})
    seasons = []
    for mth in w:
        mpm = weighted_mean_power(D, cnt, month, None, {mth: 1.0})
        for m, mode in enumerate(MODES):
            seasons.append({"month_sampled": mth, "represents_days": SEASON_DAYS.get(mth), "input": mode,
                            "mean_CF_pct_best_alt": 100 * mpm[m].max(0).mean() / rated})
    cells = res.cells.copy()
    best, abest = mp0.max(1), alts[mp0.argmax(1)]
    for m, mode in enumerate(MODES):
        key = mode.replace(" ", "_").replace("/", "").replace("(", "").replace(")", "")
        cells[f"CF_{key}"] = best[m] / rated
        cells[f"alt_{key}"] = abest[m]
        lo = np.array([alts[mp0[m, :, c] >= 0.98 * mp0[m, :, c].max()].min() if mp0[m, :, c].max() > 0 else np.nan for c in range(len(cells))])
        hi = np.array([alts[mp0[m, :, c] >= 0.98 * mp0[m, :, c].max()].max() if mp0[m, :, c].max() > 0 else np.nan for c in range(len(cells))])
        cells[f"altband_lo_{key}"], cells[f"altband_hi_{key}"] = lo, hi
    return {"table": tab, "curves": pd.DataFrame(curves), "seasons": pd.DataFrame(seasons), "cells": cells,
            "weights": {int(k): float(v) for k, v in w.items()}, "n_days": int(len(cnt)), "n_boot": n_boot}


def fallback_report(res: engine.E3Result) -> pd.DataFrame:
    """Where does the energy gap between a network and ERA5 direct come from: hours the network was used, or hours it fell back to the
    1/7 law (100 m wind below 3 m/s)? Plain sample means over all cells and sampled times (NOT season-weighted): a diagnostic.
    Columns per input and altitude: CF_pct (all hours), CF_pct_from_fallback_hours (the part earned in fallback hours), share_of_hours_fallback."""
    rated = res.meta["rated_power_W"]
    nm, na, nc, nt = res.power_w.shape
    tot = res.power_w.sum(axis=(2, 3)) / (nc * nt) / rated * 100
    fb = res.fb_power_sum.sum(axis=2) / (nc * nt) / rated * 100
    share = float(res.fb_count.sum() / (nc * nt))
    rows = []
    for m, mode in enumerate(MODES):
        for k, a in enumerate(res.altitudes):
            rows.append({"input": mode, "altitude_m": float(a), "CF_pct": float(tot[m, k]), "CF_pct_from_fallback_hours": float(fb[m, k]),
                         "CF_pct_from_network_hours": float(tot[m, k] - fb[m, k]), "share_of_hours_fallback": share})
    return pd.DataFrame(rows)


def fallback_text(F: pd.DataFrame) -> str:
    """Printed table: ERA5 direct vs PINN, split into network hours and fallback hours, by altitude (percentage points of capacity factor)."""
    e = F[F["input"] == REF].set_index("altitude_m")
    p = F[F["input"] == "ERA5 PINN"].set_index("altitude_m")
    L = [f"Where the PINN-minus-ERA5 gap comes from (percentage points of capacity factor; plain mean of all sampled times, not season-weighted)",
         f"  share of cell-times where the networks fall back to the 1/7 law: {100 * float(p['share_of_hours_fallback'].iloc[0]):.1f} %",
         "  altitude   ERA5 total   PINN total   gap (PINN-ERA5)   gap in network hours   gap in fallback hours"]
    for a in p.index:
        g_t = p.loc[a, "CF_pct"] - e.loc[a, "CF_pct"]
        g_n = p.loc[a, "CF_pct_from_network_hours"] - e.loc[a, "CF_pct_from_network_hours"]
        g_f = p.loc[a, "CF_pct_from_fallback_hours"] - e.loc[a, "CF_pct_from_fallback_hours"]
        L.append(f"  {a:6.0f} m   {e.loc[a, 'CF_pct']:9.2f}   {p.loc[a, 'CF_pct']:9.2f}   {g_t:+14.2f}   {g_n:+19.2f}   {g_f:+20.2f}")
    return "\n".join(L)


def cell_profile(res: engine.E3Result) -> dict:
    """Per cell: capacity factor (fraction of rated) at each altitude, for each sampled month, for ERA5 direct and the PINN. For the dashboard."""
    D, cnt, month = day_structure(res)
    rated = res.meta["rated_power_W"]
    w = weights_for(np.unique(month))
    months = np.array(sorted(w))
    out = {"lat": res.cells["lat"].to_numpy(), "lon": res.cells["lon"].to_numpy(), "altitudes": res.altitudes, "months": months,
           "weights": np.array([w[m] for m in months]), "days": np.array([SEASON_DAYS.get(int(m), 0) for m in months])}
    for mode, key in ((REF, "era5"), ("ERA5 PINN", "pinn")):
        mi = MODES.index(mode)
        out[f"cf_{key}"] = np.stack([weighted_mean_power(D, cnt, month, None, {m: 1.0})[mi] / rated for m in months], axis=-1).astype("f4")   # (alt, cell, month)
    return out


def run_heldout(train_year: str, test_year: str, config_id: str = "e4-tud-20kw-25m2", stride: int = 2, alt_step: float = 50.0,
                n_boot: int = 500, verbose: bool = True, cell_mask=None) -> dict:
    from awe_atlas.era5pinn import dataset as ds
    if str(train_year) == str(test_year):
        raise ValueError("train_year and test_year must differ (that is the point of this run)")
    pinn_name, nn_name = f"era5_pinn_tr{train_year}", f"era5_nn_nophysics_tr{train_year}"
    res = engine.run([ds.load_year(test_year)], config_id=config_id, stride=stride, alt_step=alt_step,
                     pinn_name=pinn_name, nn_name=nn_name, verbose=verbose, cell_mask=cell_mask)
    S = summarise(res, n_boot=n_boot)
    d = output_dir() / "e3" / config_id / f"heldout_train{train_year}_test{test_year}"
    d.mkdir(parents=True, exist_ok=True)
    S["table"].to_csv(d / "input_comparison_ci.csv", index=False)
    S["curves"].to_csv(d / "capacity_factor_by_altitude_ci.csv", index=False)
    S["seasons"].to_csv(d / "capacity_factor_by_season.csv", index=False)
    S["cells"].to_csv(d / "cell_results.csv", index=False)
    F = fallback_report(res)
    F.to_csv(d / "fallback_split.csv", index=False)
    S["fallback"] = F
    np.savez_compressed(d / "cell_profile.npz", **cell_profile(res))
    meta = {**res.meta, "train_year": str(train_year), "test_year": str(test_year), "season_weights": S["weights"],
            "season_days": SEASON_DAYS, "n_days": S["n_days"], "n_boot": S["n_boot"], "models": [pinn_name, nn_name],
            "note": "annual numbers are indicative: 4 sampled months, season-weighted, no 21 UTC slot"}
    (d / "summary.json").write_text(json.dumps(meta, indent=2, default=str))
    S["dir"], S["meta"] = d, meta
    return S


def headline(S: dict) -> str:
    t = S["table"]
    L = [f"E3 held out: train {S['meta']['train_year']} -> test {S['meta']['test_year']} | cells {S['meta']['n_cells']} | "
         f"{S['n_days']} days | season-weighted, 95% day-bootstrap CI",
         f"{'input':22s} {'CF %':>16s} {'bias vs ERA5 %':>20s} {'Spearman':>16s} {'top10 overlap':>16s} {'national best alt':>18s} {'98% band m':>12s}"]
    for _, r in t.iterrows():
        L.append(f"{r['input']:22s} {r.mean_CF_pct:6.2f} [{r.mean_CF_pct_lo:5.2f},{r.mean_CF_pct_hi:5.2f}] "
                 f"{r.bias_vs_ref_pct:+7.1f} [{r.bias_vs_ref_pct_lo:+6.1f},{r.bias_vs_ref_pct_hi:+6.1f}] "
                 f"{r.spearman_vs_ref:6.3f} [{r.spearman_vs_ref_lo:5.3f},{r.spearman_vs_ref_hi:5.3f}] "
                 f"{r.top10_overlap:5.2f} [{r.top10_overlap_lo:4.2f},{r.top10_overlap_hi:4.2f}] "
                 f"{r.national_opt_alt_m:8.0f} [{r.national_opt_alt_m_lo:4.0f},{r.national_opt_alt_m_hi:4.0f}] "
                 f"{r.alt_band98_lo_m:5.0f}-{r.alt_band98_hi_m:4.0f}")
    return "\n".join(L)
