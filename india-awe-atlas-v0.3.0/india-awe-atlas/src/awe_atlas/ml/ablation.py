"""Ablation protocol: does the physics term help?

Run the same model, splits and seeds with lambda_phys = 0 and lambda_phys in a grid; report held-out
RMSE per fold and the paired difference with a sign test across folds. A PINN claim requires
(1) beating raw reanalysis, (2) beating the best conventional baseline, (3) a consistent paired
improvement over lambda_phys = 0. Otherwise the conclusion is 'no demonstrated benefit'.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_comparison(rmse_with: np.ndarray, rmse_without: np.ndarray) -> dict:
    d = np.asarray(rmse_without) - np.asarray(rmse_with)
    n_pos = int((d > 0).sum())
    p = float(stats.binomtest(n_pos, len(d), 0.5, alternative="greater").pvalue) if len(d) else np.nan
    return {"mean_improvement": float(d.mean()), "folds_improved": n_pos, "n_folds": len(d), "sign_test_p": p,
            "conclusion": "consistent improvement" if (len(d) >= 5 and p < 0.05) else "no demonstrated benefit"}
