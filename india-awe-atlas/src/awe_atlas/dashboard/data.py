"""Files and lookups behind the dashboard (no plotting, no network)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from awe_atlas.dashboard.gis import haversine_km
from awe_atlas.utils.configuration import data_dir, output_dir

MODEL_KEY = "ERA5_PINN"          # column suffix of the headline input in cell_results.csv (CF_ERA5_PINN, alt_ERA5_PINN, ...)
REF_KEY = "ERA5_direct"
MAX_CELL_DISTANCE_KM = 60.0      # farther than this from every cell the point is outside the atlas (the grid is 0.25 deg, about 28 km)
NOT_EVALUATED_WHY = "terrain too high: the ERA5 pressure-level data stops at 800 hPa, below the kite height there"

# relative position among the usable (non-protected) atlas cells -> words. Percentile of the annual capacity factor.
VERDICT_BANDS = [(90.0, "Very good", "among the best 10% of atlas cells"), (70.0, "Good", "in the top 30% of atlas cells"),
                 (40.0, "Moderate", "around the middle of the atlas"), (0.0, "Weak", "in the lower 40% of atlas cells")]


def dash_dir() -> Path:
    d = output_dir() / "dashboard"
    d.mkdir(parents=True, exist_ok=True)
    return d


def files() -> dict:
    d = dash_dir()
    return {"cells": d / "atlas_cells.csv", "tables": d / "power_tables.npz", "meta": d / "meta.json",
            "protected": d / "protected_areas.geojson", "display": d / "protected_display.geojson",
            "boundary": data_dir() / "gis" / "india_boundary.geojson"}


def ready() -> tuple[bool, list[str]]:
    f = files()
    missing = [k for k in ("cells", "tables", "meta") if not f[k].exists()]
    return not missing, missing


def load_meta() -> dict:
    return json.loads(files()["meta"].read_text())


def load_cells() -> pd.DataFrame:
    c = pd.read_csv(files()["cells"])
    if "evaluated" not in c.columns:          # atlas built before "not evaluated" cells existed
        c["evaluated"] = True
    return c


def nearest_cell(cells: pd.DataFrame, lat: float, lon: float) -> tuple[pd.Series, float]:
    d = haversine_km(lat, lon, cells["lat"].to_numpy(), cells["lon"].to_numpy())
    i = int(np.argmin(d))
    return cells.iloc[i], float(d[i])


def verdict(pct: float | None, protected: bool, outside_atlas: bool) -> tuple[str, str]:
    """(label, one-line reason). Protected area overrides everything; outside the atlas gives no verdict."""
    if outside_atlas:
        return "No verdict", "the point is outside the area the atlas covers"
    if protected:
        return "Excluded", "the point lies inside a protected area"
    if pct is None or not np.isfinite(pct):
        return "No verdict", "no atlas value for the nearest cell"
    for lo, label, why in VERDICT_BANDS:
        if pct >= lo:
            return label, why
    return "Weak", VERDICT_BANDS[-1][2]


def annual_energy_kwh(cf: float, rated_W: float) -> float:
    return float(cf) * rated_W / 1000.0 * 8760.0
