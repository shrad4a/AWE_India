"""Train and evaluate the ERA5 PINN against baselines (E2). Results go to outputs/era5_pinn/."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd

from awe_atlas.era5pinn import dataset as ds
from awe_atlas.era5pinn.model import (Config, ERA5ProfilePINN, evaluate_rows, fit_stability_power_law,
                                      negative_shear_rows, power_law)
from awe_atlas.utils.configuration import output_dir
from awe_atlas.utils.provenance import register_experiment


def concat_samples(parts: list[dict]) -> dict:
    if len(parts) == 1:
        return parts[0]
    out, off = {}, 0
    for k in parts[0]:
        if k in ("feature_names",):
            out[k] = parts[0][k]
        elif k == "stats":
            out[k] = {f"part{i}": p["stats"] for i, p in enumerate(parts)}
        elif k == "row_prof":
            vals = []
            for p in parts:
                vals.append(p[k] + off)
                off += len(p["F"])
            out[k] = np.concatenate(vals)
        else:
            out[k] = np.concatenate([p[k] for p in parts])
    return out


def run(years=("2024",), n_profiles: int = 60000, cfg: Config | None = None, arrays: list[dict] | None = None,
        verbose=True, seeds=(0, 1, 2), holdout_year=None, train_fraction: float = 1.0, save: bool = True,
        tag: str = "") -> dict:
    """holdout_year: that year is used ONLY as the test set (train/validate on the other years)."""
    cfg = cfg or Config()
    years = [str(y) for y in years]
    parts = {}
    for i, y in enumerate(years):
        A = arrays[i] if arrays is not None else ds.load_year(y)
        parts[y] = ds.build_samples(A, n_profiles=n_profiles, seed=cfg.seed + i)
        del A
    if holdout_year is None:
        S = concat_samples(list(parts.values()))
        sp = ds.split(S, seed=cfg.seed)
    else:
        hy = str(holdout_year)
        if hy not in parts or len(parts) < 2:
            raise ValueError("holdout_year must be one of >= 2 years")
        S_tr = concat_samples([p for y, p in parts.items() if y != hy])
        sp_tr = ds.split(S_tr, seed=cfg.seed)
        hold = parts[hy]
        S = concat_samples([S_tr, hold])
        z = np.zeros(len(hold["F"]), bool)
        sp = {"train": np.concatenate([sp_tr["train"], z]), "val": np.concatenate([sp_tr["val"], z]),
              "test": np.concatenate([np.zeros(len(S_tr["F"]), bool), hold["keep"]])}
    if train_fraction < 1.0:                       # data-scarcity experiment: use a random fraction of the training profiles
        rng_f = np.random.default_rng(cfg.seed + 99)
        idx = np.where(sp["train"])[0]
        keep_idx = rng_f.choice(idx, max(50, int(len(idx) * train_fraction)), replace=False)
        m = np.zeros(len(sp["train"]), bool)
        m[keep_idx] = True
        sp["train"] = m
    if verbose:
        print("profiles train/val/test:", {k: int(v.sum()) for k, v in sp.items()})

    stab_fn, alphas = fit_stability_power_law(S, sp["train"])
    base = {"power law 1/7 (from 100 m)": power_law(1 / 7), "stability-class power law": stab_fn}
    bands = (("AWE band 150-500 m", (150, 500)), ("150-250 m", (150, 250)), ("250-500 m", (250, 500)),
             ("500-1000 m", (500, 1000)))

    def score(name, fn, seed):
        out = [{"model": name, "seed": seed, "subset": lab, **evaluate_rows(S, sp["test"], fn, b)} for lab, b in bands]
        out.append({"model": name, "seed": seed, "subset": "negative-shear cases 150-500 m",
                    **evaluate_rows(S, sp["test"], fn, (150, 500), subset=negative_shear_rows)})
        return out

    rows = []
    for name, fn in base.items():
        rows += score(name, fn, -1)
    pinn = None
    for sd in seeds:
        c_p = replace(cfg, seed=sd)
        m_p = ERA5ProfilePINN(c_p, n_features=S["F"].shape[1]).fit(S, sp["train"], sp["val"], verbose=verbose and sd == seeds[0])
        m_n = ERA5ProfilePINN(replace(c_p, lam_sl=0.0, lam_ml=0.0, lam_gnd=0.0), n_features=S["F"].shape[1]).fit(
            S, sp["train"], sp["val"], verbose=False)
        rows += score("ERA5 PINN", m_p.predict, sd) + score("NN without physics (ablation)", m_n.predict, sd)
        if verbose:
            print(f"seed {sd} done")
        if pinn is None:
            pinn, nophys = m_p, m_n
    per_seed = pd.DataFrame(rows)
    res = per_seed.groupby(["model", "subset"], sort=False).agg(n=("n", "first"), rmse_ms=("rmse_ms", "mean"),
                                                                 rmse_sd=("rmse_ms", "std"), bias_ms=("bias_ms", "mean"),
                                                                 veer_mae_deg=("veer_mae_deg", "mean")).reset_index()
    main = res[res.subset == "AWE band 150-500 m"].set_index("model")["rmse_ms"]
    pp = per_seed[(per_seed.subset == "AWE band 150-500 m") & (per_seed.model == "ERA5 PINN")].set_index("seed")["rmse_ms"]
    nn = per_seed[(per_seed.subset == "AWE band 150-500 m") & (per_seed.model == "NN without physics (ablation)")].set_index("seed")["rmse_ms"]
    summary = {"years": list(map(str, years)), "split_profiles": {k: int(v.sum()) for k, v in sp.items()},
               "data_stats": S["stats"], "stability_power_law_alphas": alphas, "seeds": list(seeds), "holdout_year": None if holdout_year is None else str(holdout_year),
               "best_model_AWE_band": main.idxmin(), "rmse_AWE_band_ms": main.round(3).to_dict(),
               "physics_vs_ablation_ms": float(main["NN without physics (ablation)"] - main["ERA5 PINN"]),
               "physics_better_in_seeds": f"{int((pp < nn).sum())}/{len(pp)}"}
    if not save:
        return {"results": res, "per_seed": per_seed, "summary": summary, "model": pinn}
    d = output_dir() / "era5_pinn"
    d.mkdir(parents=True, exist_ok=True)
    # tag != "" keeps the tagged models (e.g. era5_pinn_tr2023) separate from the default ones, so a
    # bidirectional or held-out-year run never overwrites the production models
    res.to_csv(d / f"test_results{tag}.csv", index=False)
    per_seed.to_csv(d / f"test_results_per_seed{tag}.csv", index=False)
    pinn.save(f"era5_pinn{tag}", extra={"summary": summary})
    nophys.save(f"era5_nn_nophysics{tag}")
    (d / f"summary{tag}.json").write_text(json.dumps(summary, indent=2, default=str))
    eid = register_experiment("era5_pinn", {"years": summary["years"], "n_profiles": n_profiles, "config": vars(cfg)},
                              outputs=summary)
    summary["experiment_id"] = eid
    return {"results": res, "summary": summary, "model": pinn}


def learning_curve(years, holdout_year=None, fractions=(0.02, 0.05, 0.1, 0.25, 1.0), n_profiles: int = 60000,
                   cfg: Config | None = None, seeds=(0, 1, 2), arrays=None, verbose=True) -> pd.DataFrame:
    """PINN vs no-physics network as a function of training-set size (does physics help when data is scarce?).
    Does NOT overwrite the saved models."""
    cfg = cfg or Config()
    out = []
    for f in fractions:
        r = run(years, n_profiles=n_profiles, cfg=cfg, arrays=arrays, verbose=False, seeds=seeds, holdout_year=holdout_year,
                train_fraction=f, save=False)
        ps = r["per_seed"]
        for subset in ("AWE band 150-500 m", "negative-shear cases 150-500 m"):
            for model in ("ERA5 PINN", "NN without physics (ablation)", "power law 1/7 (from 100 m)"):
                v = ps[(ps.subset == subset) & (ps.model == model)]["rmse_ms"]
                out.append({"train_fraction": f, "n_train": r["summary"]["split_profiles"]["train"], "subset": subset,
                            "model": model, "rmse_ms": v.mean(), "rmse_sd": v.std() if len(v) > 1 else np.nan})
        if verbose:
            band = ps[ps.subset == "AWE band 150-500 m"].groupby("model")["rmse_ms"].mean()
            print(f"fraction {f}: n_train={r['summary']['split_profiles']['train']} | " +
                  " | ".join(f"{k[:12]}={v:.3f}" for k, v in band.items()))
    df = pd.DataFrame(out)
    d = output_dir() / "era5_pinn"
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "learning_curve.csv", index=False)
    return df
