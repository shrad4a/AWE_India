"""Parameter distributions for uncertainty propagation.

Distribution specs (from configuration 'uncertainty' fields):
  {type: uniform|range, low, high}   -> uniform on [low, high] ('range' is treated as uniform; stated)
  {type: normal, mean?, sd, low?, high?} -> normal (mean defaults to nominal value), optionally truncated
  {type: triangular, low, mode?, high}
Parameters without an uncertainty spec are held at their nominal value — this UNDERSTATES total
uncertainty, and the list of fixed parameters is reported with every result.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def sample(spec: dict, nominal: float, n: int, rng: np.random.Generator) -> np.ndarray:
    t = spec.get("type")
    if t in ("uniform", "range"):
        return rng.uniform(spec["low"], spec["high"], n)
    if t == "normal":
        mu, sd = spec.get("mean", nominal), spec["sd"]
        lo, hi = spec.get("low", -np.inf), spec.get("high", np.inf)
        a, b = (lo - mu) / sd, (hi - mu) / sd
        return stats.truncnorm.rvs(a, b, loc=mu, scale=sd, size=n, random_state=rng)
    if t == "triangular":
        lo, hi = spec["low"], spec["high"]
        mode = spec.get("mode", nominal)
        return rng.triangular(lo, mode, hi, n)
    raise ValueError(f"unsupported distribution type {t!r}")


def describe(spec: dict | None) -> str:
    if not spec:
        return "fixed (no uncertainty specified)"
    t = spec.get("type")
    if t in ("uniform", "range"):
        return f"uniform[{spec['low']}, {spec['high']}]"
    if t == "normal":
        return f"normal(mean={spec.get('mean', 'nominal')}, sd={spec['sd']})"
    return str(spec)
