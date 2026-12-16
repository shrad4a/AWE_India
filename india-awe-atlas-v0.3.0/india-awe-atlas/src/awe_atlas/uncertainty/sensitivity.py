"""Global sensitivity from Monte Carlo samples.

* Spearman rank correlation (monotonic association)
* Standardised regression coefficients (SRC) with the linear-model R^2. Variance shares SRC^2 are
  meaningful only when R^2 is high (rule of thumb >= 0.7); the R^2 is always reported alongside.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def sensitivity_table(samples: pd.DataFrame, output: str = "annual_energy_kWh") -> tuple[pd.DataFrame, float]:
    y = samples[output].to_numpy(float)
    X = samples.drop(columns=[output])
    X = X.loc[:, X.std() > 0]
    if X.empty or np.std(y) == 0:
        return pd.DataFrame(), np.nan
    Z = (X - X.mean()) / X.std()
    yz = (y - y.mean()) / y.std()
    A = np.column_stack([Z.to_numpy(), np.ones(len(yz))])
    coef, *_ = np.linalg.lstsq(A, yz, rcond=None)
    pred = A @ coef
    r2 = float(1 - np.sum((yz - pred) ** 2) / np.sum((yz - yz.mean()) ** 2))
    src = coef[:-1]
    rho = [stats.spearmanr(X[c], y)[0] for c in X.columns]
    df = pd.DataFrame({"parameter": X.columns, "spearman_rho": rho, "SRC": src, "SRC2_share": src ** 2 / np.sum(src ** 2)})
    return df.sort_values("SRC2_share", ascending=False).reset_index(drop=True), r2
