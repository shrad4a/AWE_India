"""Validation design for the ERA5 profile models (experiment E2).

Three checks, all on REAL ERA5 samples, all reported with day-block bootstrap confidence intervals:

1. Bidirectional year hold-out. Train on year A, test on the unseen year B, then the reverse. With three or more years
   a leave-one-year-out run (train on all other years) is added.
2. Leave-one-region-out with a buffer. The training data exclude the held-out region AND a buffer ring around it
   (default 2 degrees), because neighbouring 0.25 degree cells are strongly correlated and a random cell split would leak.
   Each region is tested twice: in the unseen year (space and time held out), and in the training year
   (space held out only).
3. Block bootstrap. The unit of resampling is the calendar day (all cells and all 3-hourly slots of a day move
   together), because profiles from one day share the same weather. CIs are the 2.5 and 97.5 percentiles over the
   bootstrap draws. Paired differences between models use the same draws.

Scoring is against ERA5 itself. That checks how well each profile model reproduces ERA5 above 100 m from the 100 m wind
and the local state; it is NOT a comparison with the real atmosphere (IGRA and NIWE play that role in other experiments).

Models: 1/7 power law, stability-class power law, plain NN (no physics), ERA5 PINN. Metrics in the 150-500 m kite band
(and other bands): RMSE, MAE, bias of wind speed in m/s.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from awe_atlas.era5pinn import dataset as ds
from awe_atlas.era5pinn.model import Config, ERA5ProfilePINN, fit_stability_power_law, power_law
from awe_atlas.era5pinn.train import concat_samples
from awe_atlas.utils.configuration import output_dir

from dataclasses import replace

# Boxes (lat0, lat1, lon0, lon1) over the Indian mainland. They do not overlap. Names describe the climate regime.
REGIONS = {
    "North-West (Rajasthan, Gujarat)": (22.0, 30.0, 68.0, 76.0),
    "Deccan-West (Maharashtra, N Karnataka)": (14.0, 21.0, 73.0, 79.0),
    "Southern peninsula (TN, Kerala, S Karnataka)": (8.0, 14.0, 74.0, 80.0),
    "East coast (Andhra, Odisha)": (14.0, 22.0, 79.0, 88.0),
    "North-Central plains (UP, Bihar, MP)": (22.0, 29.0, 77.0, 88.0),
}
MODELS = ["1/7 power law", "Stability power law", "NN (no physics)", "ERA5 PINN"]
SUBSETS = ["AWE band 150-500 m", "150-250 m", "250-500 m", "500-1000 m", "stable 150-500 m", "neutral 150-500 m",
           "unstable 150-500 m", "negative shear 150-500 m"]


# ------------------------------------------------------------------ scoring
def band_rows(S: dict, prof_mask: np.ndarray, lo=150.0, hi=1000.0) -> np.ndarray:
    return np.where(prof_mask[S["row_prof"]] & (S["row_h"] >= lo) & (S["row_h"] <= hi))[0]


def row_errors(S: dict, rows: np.ndarray, fn) -> np.ndarray:
    """Predicted minus ERA5 wind speed [m/s] for the given rows."""
    P = S["row_prof"][rows]
    rp, rq = fn(S["F"][P], S["row_h"][rows])
    s100 = S["s100"][P]
    return (np.hypot(rp, rq) - np.hypot(S["row_rpar"][rows], S["row_rperp"][rows])) * s100


def subset_masks(S: dict, rows: np.ndarray) -> dict:
    h = S["row_h"][rows]
    P = S["row_prof"][rows]
    band = (h >= 150) & (h <= 500)
    dth = S["dthdz"][P]
    neg = np.hypot(S["row_rpar"][rows], S["row_rperp"][rows]) < 1.0
    return {"AWE band 150-500 m": band,
            "150-250 m": (h >= 150) & (h <= 250), "250-500 m": (h >= 250) & (h <= 500), "500-1000 m": (h >= 500) & (h <= 1000),
            "stable 150-500 m": band & (dth > 2.0), "neutral 150-500 m": band & (dth >= -2.0) & (dth <= 2.0),
            "unstable 150-500 m": band & (dth < -2.0), "negative shear 150-500 m": band & neg}


def _day_sums(inv, nd, m, e):
    i, w = inv[m], e[m]
    return np.stack([np.bincount(i, minlength=nd).astype(float), np.bincount(i, w, nd), np.bincount(i, w * w, nd),
                     np.bincount(i, np.abs(w), nd)])


def _metrics(tot):
    """tot (..., 4): n, sum e, sum e^2, sum |e| -> rmse, mae, bias."""
    n = np.maximum(tot[..., 0], 1e-12)
    return np.sqrt(tot[..., 2] / n), tot[..., 3] / n, tot[..., 1] / n


def score_models(S: dict, prof_mask: np.ndarray, models: dict, n_boot: int = 2000, seed: int = 0, label: dict | None = None) -> pd.DataFrame:
    """models: {name: [predict_fn per seed]} (baselines: one fn). Returns one row per (model, subset) with bootstrap CIs
    and paired differences."""
    rows = band_rows(S, prof_mask)
    if len(rows) == 0:
        return pd.DataFrame(), pd.DataFrame()
    masks = subset_masks(S, rows)
    day = S["day"][S["row_prof"][rows]]
    ud, inv = np.unique(day, return_inverse=True)
    nd = len(ud)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nd, (n_boot, nd))
    err = {name: [row_errors(S, rows, fn) for fn in fns] for name, fns in models.items()}
    out, boots = [], {}
    for sub in SUBSETS:
        m = masks[sub]
        if m.sum() < 30:
            continue
        for name in models:
            sums = np.stack([_day_sums(inv, nd, m, e) for e in err[name]])           # (nseed, 4, nd)
            tot_pt = sums.sum(-1)                                                      # (nseed, 4)
            r, a, b = _metrics(tot_pt)
            tot_b = sums[:, :, idx].sum(-1)                                            # (nseed, 4, n_boot)
            rb, ab, bb = _metrics(np.moveaxis(tot_b, 1, -1))                           # (nseed, n_boot)
            rb, ab, bb = rb.mean(0), ab.mean(0), bb.mean(0)
            boots[(sub, name)] = rb
            ci = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))  # noqa: E731
            out.append({"subset": sub, "model": name, "n_rows": int(m.sum()), "n_days": nd, "n_seeds": len(err[name]),
                        "rmse_ms": float(r.mean()), "rmse_lo": ci(rb)[0], "rmse_hi": ci(rb)[1],
                        "rmse_seed_sd": float(r.std(ddof=1)) if len(r) > 1 else np.nan,
                        "mae_ms": float(a.mean()), "mae_lo": ci(ab)[0], "mae_hi": ci(ab)[1],
                        "bias_ms": float(b.mean()), "bias_lo": ci(bb)[0], "bias_hi": ci(bb)[1]})
    df = pd.DataFrame(out)
    # paired differences with the same bootstrap draws (negative = first model better)
    pairs = [("ERA5 PINN", "1/7 power law"), ("NN (no physics)", "1/7 power law"), ("ERA5 PINN", "NN (no physics)"),
             ("ERA5 PINN", "Stability power law")]
    meta = []
    for sub in df["subset"].unique():
        for a_, b_ in pairs:
            if (sub, a_) in boots and (sub, b_) in boots:
                d = boots[(sub, a_)] - boots[(sub, b_)]
                ra = df[(df.subset == sub) & (df.model == a_)]["rmse_ms"].iloc[0]
                rbv = df[(df.subset == sub) & (df.model == b_)]["rmse_ms"].iloc[0]
                meta.append({"subset": sub, "comparison": f"{a_} minus {b_}", "delta_rmse_ms": float(ra - rbv),
                             "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
                             "p_first_better": float((d < 0).mean())})
    diff = pd.DataFrame(meta)
    for d_ in (df, diff):
        for k, v in (label or {}).items():
            d_.insert(0, k, v)
    return df, diff


# ------------------------------------------------------------------ model fitting
def fit_models(S_tr: dict, train_mask, val_mask, cfg: Config, seeds, verbose=False):
    stab_fn, alphas = fit_stability_power_law(S_tr, train_mask)
    fns = {"1/7 power law": [power_law(1 / 7)], "Stability power law": [stab_fn], "NN (no physics)": [], "ERA5 PINN": []}
    first = {}
    nf = S_tr["F"].shape[1]
    for k, sd in enumerate(seeds):
        c = replace(cfg, seed=sd)
        pinn = ERA5ProfilePINN(c, nf).fit(S_tr, train_mask, val_mask, verbose=verbose and k == 0)
        nn = ERA5ProfilePINN(replace(c, lam_sl=0.0, lam_ml=0.0, lam_gnd=0.0), nf).fit(S_tr, train_mask, val_mask, verbose=False)
        fns["ERA5 PINN"].append(pinn.predict)
        fns["NN (no physics)"].append(nn.predict)
        if k == 0:
            first = {"pinn": pinn, "nn": nn}
    return fns, alphas, first


def _schemes(years):
    years = [str(y) for y in years]
    sch = [([a], b) for a, b in itertools.permutations(years, 2)]
    if len(years) >= 3:
        sch += [([y for y in years if y != b], b) for b in years]
    return sch


def region_masks(S: dict, boxes: dict = REGIONS, buffer_deg: float = 2.0) -> dict:
    lat, lon = S["lat"], S["lon"]
    out = {}
    for name, (a, b, c, d) in boxes.items():
        inside = (lat >= a) & (lat < b) & (lon >= c) & (lon < d)
        near = (lat >= a - buffer_deg) & (lat < b + buffer_deg) & (lon >= c - buffer_deg) & (lon < d + buffer_deg)
        out[name] = (inside, near)
    return out


# ------------------------------------------------------------------ main entry
def run_validation(years=("2023", "2024"), n_profiles: int = 60000, cfg: Config | None = None, seeds=(0, 1, 2),
                   n_boot: int = 2000, buffer_deg: float = 2.0, regional: bool = True, save: bool = True, samples: dict | None = None,
                   save_models: bool = True, verbose: bool = True, holdout: str | None = None) -> dict:
    """samples: optional {year: build_samples dict} (tests only). Otherwise real ERA5 files are read from data/raw/era5.
    holdout: if given (e.g. "2025"), run ONE scheme: train on all other years pooled, test on the holdout year, and run the
    regional hold-out on that scheme. Without it: every ordered single-year pair (bidirectional), plus leave-one-year-out
    when there are three or more years."""
    cfg = cfg or Config()
    years = [str(y) for y in years]
    if samples is None:
        samples = {}
        for i, y in enumerate(years):
            A = ds.load_year(y)
            samples[y] = ds.build_samples(A, n_profiles=n_profiles, seed=cfg.seed + i)
            del A
    if len(years) < 2:
        raise ValueError("validation needs at least two ERA5 years")
    bidir, diffs, reg_tabs, reg_diffs, info = [], [], [], [], {"schemes": []}
    first_models = {}
    if holdout is not None:
        holdout = str(holdout)
        if holdout not in years:
            raise ValueError(f"holdout year {holdout} must be one of the years loaded: {years}")
        schemes = [([y for y in years if y != holdout], holdout)]
    else:
        schemes = _schemes(years)
    for tr_years, te_year in schemes:
        tag = "_tr" + "-".join(tr_years) if len(tr_years) == 1 else f"_trall-but-{te_year}"
        S_tr = concat_samples([samples[y] for y in tr_years])
        sp = ds.split(S_tr, seed=cfg.seed)
        if verbose:
            print(f"[validation] train {tr_years} -> test {te_year}: train/val profiles {int(sp['train'].sum())}/{int(sp['val'].sum())}")
        fns, alphas, first = fit_models(S_tr, sp["train"], sp["val"], cfg, seeds, verbose=False)
        S_te = samples[te_year]
        df, dd = score_models(S_te, S_te["keep"], fns, n_boot=n_boot, label={"train_years": "+".join(tr_years), "test_year": te_year})
        bidir.append(df)
        diffs.append(dd)
        info["schemes"].append({"train": tr_years, "test": te_year, "tag": tag, "alphas": alphas,
                                "n_train": int(sp["train"].sum()), "n_val": int(sp["val"].sum()), "n_test": int(S_te["keep"].sum())})
        if save_models and save:
            for nm, m_, extra in (("era5_pinn", first["pinn"], True), ("era5_nn_nophysics", first["nn"], False)):
                m_.save(f"{nm}{tag}", extra={"summary": {"stability_power_law_alphas": alphas, "train_years": tr_years, "test_year": te_year}})
        first_models[tag] = first
        # ---- leave-one-region-out, for the first scheme only (cost control): space-only AND space+time test
        if regional and len(info["schemes"]) == 1:
            rm_tr = region_masks(S_tr, buffer_deg=buffer_deg)
            rm_te = region_masks(S_te, buffer_deg=buffer_deg)
            for rname in REGIONS:
                inside_tr, near_tr = rm_tr[rname]
                train_m, val_m = sp["train"] & ~near_tr, sp["val"] & ~near_tr
                if train_m.sum() < 500 or val_m.sum() < 50:
                    continue
                fr, al, _ = fit_models(S_tr, train_m, val_m, cfg, seeds)
                # space-only test: profiles of the held-out region in the training year (excluded from training together
                # with their whole buffer ring, so no neighbouring cell was seen); space+time test: the same region in the
                # unseen year
                tests = {"unseen region + unseen year": (S_te, S_te["keep"] & rm_te[rname][0]),
                         "unseen region, training year": (S_tr, S_tr["keep"] & inside_tr)}
                for tname, (S_t, mask) in tests.items():
                    if mask.sum() < 100:
                        continue
                    d1, d2 = score_models(S_t, mask, fr, n_boot=n_boot,
                                          label={"region": rname, "test": tname, "train_years": "+".join(tr_years), "test_year": te_year,
                                                 "buffer_deg": buffer_deg})
                    reg_tabs.append(d1)
                    reg_diffs.append(d2)
                if verbose:
                    print(f"[validation] region held out: {rname} (train profiles {int(train_m.sum())})")
    out = {"bidirectional": pd.concat(bidir, ignore_index=True), "bidirectional_paired": pd.concat(diffs, ignore_index=True),
           "regional": pd.concat(reg_tabs, ignore_index=True) if reg_tabs else pd.DataFrame(),
           "regional_paired": pd.concat(reg_diffs, ignore_index=True) if reg_diffs else pd.DataFrame(), "info": info}
    if save:
        d = output_dir() / "validation"
        d.mkdir(parents=True, exist_ok=True)
        for k in ("bidirectional", "bidirectional_paired", "regional", "regional_paired"):
            out[k].to_csv(d / f"{k}.csv", index=False)
        (d / "info.json").write_text(json.dumps({**info, "years": years, "n_profiles": n_profiles, "seeds": list(seeds),
                                                 "n_boot": n_boot, "buffer_deg": buffer_deg, "regions": REGIONS}, indent=2, default=str))
    return out


def headline(out: dict) -> str:
    """Compact text table of the kite-band result for the console."""
    b = out["bidirectional"]
    b = b[b.subset == "AWE band 150-500 m"]
    lines = ["AWE band 150-500 m, RMSE vs ERA5 in m/s [95% day-bootstrap CI]"]
    for (tr, te), g in b.groupby(["train_years", "test_year"], sort=False):
        lines.append(f"  train {tr} -> test {te}")
        for _, r in g.iterrows():
            lines.append(f"    {r.model:22s} {r.rmse_ms:6.3f} [{r.rmse_lo:6.3f}, {r.rmse_hi:6.3f}]  bias {r.bias_ms:+.3f}")
    p = out["bidirectional_paired"]
    p = p[p.subset == "AWE band 150-500 m"]
    lines.append("paired differences in RMSE (negative = first model better), 95% CI")
    for _, r in p.iterrows():
        lines.append(f"  {r.train_years}->{r.test_year}  {r.comparison:42s} {r.delta_rmse_ms:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]")
    return "\n".join(lines)
