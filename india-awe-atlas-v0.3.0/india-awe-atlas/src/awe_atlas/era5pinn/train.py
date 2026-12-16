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
        verbose=True) -> dict:
    cfg = cfg or Config()
    parts = []
    for i, y in enumerate(years):
        A = arrays[i] if arrays is not None else ds.load_year(y)
        parts.append(ds.build_samples(A, n_profiles=n_profiles, seed=cfg.seed + i))
        del A
    S = concat_samples(parts)
    sp = ds.split(S, seed=cfg.seed)
    if verbose:
        print("profiles train/val/test:", {k: int(v.sum()) for k, v in sp.items()})

    pinn = ERA5ProfilePINN(cfg, n_features=S["F"].shape[1]).fit(S, sp["train"], sp["val"], verbose=verbose)
    nophys = ERA5ProfilePINN(replace(cfg, lam_sl=0.0, lam_ml=0.0, lam_gnd=0.0), n_features=S["F"].shape[1]).fit(
        S, sp["train"], sp["val"], verbose=False)
    stab_fn, alphas = fit_stability_power_law(S, sp["train"])
    models = {"power law 1/7 (from 100 m)": power_law(1 / 7), "stability-class power law": stab_fn,
              "NN without physics (ablation)": nophys.predict, "ERA5 PINN": pinn.predict}

    rows = []
    for name, fn in models.items():
        for label, band in (("AWE band 150-500 m", (150, 500)), ("150-250 m", (150, 250)), ("250-500 m", (250, 500)),
                            ("500-1000 m", (500, 1000))):
            r = evaluate_rows(S, sp["test"], fn, band)
            rows.append({"model": name, "subset": label, **r})
        r = evaluate_rows(S, sp["test"], fn, (150, 500), subset=negative_shear_rows)
        rows.append({"model": name, "subset": "negative-shear cases 150-500 m", **r})
    res = pd.DataFrame(rows)
    main = res[res.subset == "AWE band 150-500 m"].set_index("model")["rmse_ms"]
    summary = {"years": list(map(str, years)), "split_profiles": {k: int(v.sum()) for k, v in sp.items()},
               "data_stats": S["stats"], "stability_power_law_alphas": alphas,
               "best_model_AWE_band": main.idxmin(), "rmse_AWE_band_ms": main.round(3).to_dict(),
               "physics_vs_ablation_ms": float(main["NN without physics (ablation)"] - main["ERA5 PINN"])}
    d = output_dir() / "era5_pinn"
    d.mkdir(parents=True, exist_ok=True)
    res.to_csv(d / "test_results.csv", index=False)
    pinn.save("era5_pinn", extra={"summary": summary})
    nophys.save("era5_nn_nophysics")
    (d / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    eid = register_experiment("era5_pinn", {"years": summary["years"], "n_profiles": n_profiles, "config": vars(cfg)},
                              outputs=summary)
    summary["experiment_id"] = eid
    return {"results": res, "summary": summary, "model": pinn}
