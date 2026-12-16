"""Automated quality control on harmonised profile tables. QC never modifies values silently: it
returns flags and a report; any removal is done explicitly by the caller and recorded."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REQUIRED_PROFILE_COLUMNS = ["time_utc", "lat", "lon", "source", "height_agl_m", "u_ms", "v_ms"]

QC_OK, QC_MISSING, QC_IMPLAUSIBLE, QC_BELOW_GROUND, QC_DUPLICATE = 0, 1, 2, 4, 8


@dataclass
class QCReport:
    n_rows: int
    issues: dict[str, int] = field(default_factory=dict)
    messages: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(v for k, v in self.issues.items() if k.startswith("error_"))

    def to_dict(self):
        return dict(n_rows=self.n_rows, ok=self.ok, issues=self.issues, messages=self.messages)


def qc_profiles(df: pd.DataFrame, max_speed: float = 120.0) -> tuple[pd.DataFrame, QCReport]:
    """Add a bit-flag column ``qc_flag`` and return a report. Rows are never dropped here."""
    rep = QCReport(n_rows=len(df))
    missing_cols = [c for c in REQUIRED_PROFILE_COLUMNS if c not in df.columns]
    if missing_cols:
        rep.issues["error_missing_columns"] = len(missing_cols)
        rep.messages.append(f"missing required columns: {missing_cols}")
        return df, rep
    out = df.copy()
    flag = np.zeros(len(out), dtype=np.int16)

    t = pd.to_datetime(out["time_utc"], utc=False, errors="coerce")
    if getattr(t.dt, "tz", None) is not None and str(t.dt.tz) != "UTC":
        rep.issues["error_non_utc_timezone"] = 1
        rep.messages.append(f"timestamps carry timezone {t.dt.tz}; convert to UTC first")
    if t.isna().any():
        rep.issues["error_unparseable_time"] = int(t.isna().sum())

    bad_coord = ~out["lat"].between(-90, 90) | ~out["lon"].between(-180, 360)
    if bad_coord.any():
        rep.issues["error_invalid_coordinates"] = int(bad_coord.sum())

    miss = out[["u_ms", "v_ms", "height_agl_m"]].isna().any(axis=1).to_numpy()
    flag[miss] |= QC_MISSING
    spd = np.hypot(out["u_ms"].to_numpy(float), out["v_ms"].to_numpy(float))
    impl = spd > max_speed
    flag[impl] |= QC_IMPLAUSIBLE
    below = out["height_agl_m"].to_numpy(float) <= 0
    flag[below] |= QC_BELOW_GROUND
    keys = ["time_utc", "lat", "lon", "source", "height_agl_m"]
    dup = out.duplicated(subset=keys, keep="first").to_numpy()
    flag[dup] |= QC_DUPLICATE

    # vertical monotonicity per profile, when the original level index is available
    if "level" in out.columns:
        nonmono = 0
        for _, g in out.groupby(["time_utc", "lat", "lon", "source"], sort=False):
            z = g.sort_values("level")["height_agl_m"].to_numpy(float)
            z = z[np.isfinite(z)]
            if z.size > 1 and not (np.all(np.diff(z) < 0) or np.all(np.diff(z) > 0)):
                nonmono += 1
        if nonmono:
            rep.issues["warn_non_monotonic_profiles"] = nonmono

    if "pressure_pa" in out.columns:
        p = out["pressure_pa"].to_numpy(float)
        badp = (p <= 0) | (p > 110000)
        if np.nansum(badp):
            rep.issues["warn_invalid_pressure"] = int(np.nansum(badp))

    if "wind_direction_deg" in out.columns:
        d = out["wind_direction_deg"].to_numpy(float)
        if np.nanmax(d, initial=0) > 360 or np.nanmin(d, initial=0) < 0:
            rep.issues["error_direction_out_of_range"] = 1

    rep.issues.update(missing_values=int(miss.sum()), implausible_speed=int(impl.sum()),
                      nonpositive_height=int(below.sum()), duplicates=int(dup.sum()))
    out["qc_flag"] = flag
    return out, rep


def check_dimensions(dims: dict, expected: dict) -> list[str]:
    """Compare dataset dimension sizes with expectations; returns list of problems."""
    probs = []
    for k, v in expected.items():
        if k not in dims:
            probs.append(f"missing dimension '{k}'")
        elif v is not None and dims[k] != v:
            probs.append(f"dimension '{k}' has size {dims[k]}, expected {v}")
    return probs
