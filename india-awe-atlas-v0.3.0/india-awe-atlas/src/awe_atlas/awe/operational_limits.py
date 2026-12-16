"""Operational-state classification per time step (independent of the energy calculation)."""
from __future__ import annotations

import numpy as np
import pandas as pd

STATES = {0: "no_data", 1: "below_cut_in", 2: "operating", 3: "above_cut_out", 4: "not_net_positive"}


def classify(v_w, p_cycle_w, cut_in: float, cut_out: float) -> np.ndarray:
    v = np.asarray(v_w, float)
    p = np.asarray(p_cycle_w, float)
    s = np.zeros(v.shape, dtype=int)
    s[np.isfinite(v) & (v < cut_in)] = 1
    s[np.isfinite(v) & (v > cut_out)] = 3
    mid = np.isfinite(v) & (v >= cut_in) & (v <= cut_out)
    s[mid & (p > 0)] = 2
    s[mid & ~(p > 0)] = 4
    return s


def hours_by_state(states: np.ndarray, dt_hours: float) -> dict:
    return {STATES[k]: float((states == k).sum() * dt_hours) for k in STATES}


def operating_windows(series_states: pd.Series, dt: str = "1h") -> pd.Series:
    """Durations [h] of contiguous operating periods (state == 2)."""
    s = (series_states == 2).astype(int)
    grp = (s.diff() != 0).cumsum()
    runs = s.groupby(grp).agg(["first", "size"])
    return runs[runs["first"] == 1]["size"] * (pd.Timedelta(dt) / pd.Timedelta("1h"))
