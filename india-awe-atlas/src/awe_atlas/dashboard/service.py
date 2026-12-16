"""Everything the location checker does for one point."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd

from awe_atlas.dashboard import data as D
from awe_atlas.dashboard import live
from awe_atlas.dashboard.gis import Protected


@dataclass
class Runtime:
    meta: dict
    cells: pd.DataFrame
    tables: live.PowerTables
    model: object | None
    protected: Protected | None = None
    model_error: str = ""
    protected_path: Path | None = None
    _protected_lock: Lock = field(default_factory=Lock, repr=False)

    def get_protected(self) -> Protected | None:
        """Load protected-area geometry only when needed."""
        if self.protected is not None:
            return self.protected

        with self._protected_lock:
            if self.protected is not None:
                return self.protected

            if self.protected_path is None or not self.protected_path.exists():
                return None

            print("[gis] Loading protected-area geometry...", flush=True)
            self.protected = Protected(self.protected_path)
            print(
                f"[gis] Loaded {len(self.protected)} protected-area features.",
                flush=True,
            )

        return self.protected


def load_runtime() -> Runtime:
    ok, missing = D.ready()
    if not ok:
        raise FileNotFoundError(
            f"Dashboard data missing ({', '.join(missing)}): "
            "run `python scripts/awe_cli.py dashboard-build` first"
        )

    f = D.files()
    meta = D.load_meta()
    cells = D.load_cells()
    tables = live.PowerTables.load(f["tables"])

    model, err = None, ""

    try:
        from awe_atlas.era5pinn.model import ERA5ProfilePINN
        model = ERA5ProfilePINN.load(meta["pinn_model"])
    except Exception as e:
        err = f"{type(e).__name__}: {e}"

    # Do not load the large GIS dataset during application startup.
    prot_path = f["protected"] if f["protected"].exists() else None

    return Runtime(
        meta=meta,
        cells=cells,
        tables=tables,
        model=model,
        protected=None,
        model_error=err,
        protected_path=prot_path,
    )


@dataclass
class PointReport:
    lat: float
    lon: float
    cell: pd.Series
    cell_km: float
    outside_atlas: bool
    place: dict
    inside: list = field(default_factory=list)
    nearest_pa: tuple = (None, float("nan"))
    verdict: tuple = ("No verdict", "")
    annual_kwh_pinn: float = float("nan")
    annual_kwh_ref: float = float("nan")
    live: dict | None = None
    live_error: str = ""
    not_evaluated: bool = False


def check_point(
    rt: Runtime,
    lat: float,
    lon: float,
    fetch=None,
    geocode="default",
    with_live=True,
) -> PointReport:

    fetch = fetch or live.fetch_forecast

    geocode = (
        live.reverse_geocode if geocode == "default" else geocode
    )

    cell, km = D.nearest_cell(rt.cells, lat, lon)

    outside = (
        km > D.MAX_CELL_DISTANCE_KM
        or not bool(cell.get("in_india", True))
    )

    not_evaluated = (
        not outside
        and not bool(cell.get("evaluated", True))
    )

    place = geocode(lat, lon) if geocode else {}

    if place.get("country_code") and place["country_code"] != "IN":
        outside = True

    # Load protected geometry only when a location is checked.
    protected = rt.get_protected()

    inside = (
        protected.at(lat, lon)
        if protected is not None
        else []
    )

    near = (
        protected.nearest(lat, lon)
        if protected is not None and not inside
        else (None, float("nan"))
    )

    pct = (
        float(cell[f"pct_{D.MODEL_KEY}"])
        if (
            f"pct_{D.MODEL_KEY}" in cell
            and np.isfinite(cell[f"pct_{D.MODEL_KEY}"])
        )
        else None
    )

    verdict = D.verdict(pct, bool(inside), outside)

    if not_evaluated and not inside:
        verdict = ("No verdict", D.NOT_EVALUATED_WHY)

    rated = rt.meta["rated_power_W"]

    rep = PointReport(
        lat,
        lon,
        cell,
        km,
        outside,
        place,
        inside,
        near,
        verdict,
        D.annual_energy_kwh(
            cell[f"CF_{D.MODEL_KEY}"], rated
        ),
        D.annual_energy_kwh(
            cell[f"CF_{D.REF_KEY}"], rated
        ),
    )

    rep.not_evaluated = not_evaluated

    if with_live and not not_evaluated and not outside:
        if rt.model is None:
            rep.live_error = (
                f"profile model not available ({rt.model_error})"
            )
        else:
            try:
                df = fetch(lat, lon)

                rep.live = live.forecast_power(
                    rt.model,
                    rt.tables,
                    df,
                    lat,
                    lon,
                    float(cell["elev_km"]),
                    float(cell["log10_z0"]),
                    float(cell["blh_default_m"]),
                )

                rep.live["attrs"] = dict(df.attrs)
                rep.live["daily"] = live.daily_summary(
                    rep.live["hourly"]
                )

            except live.LiveUnavailable as e:
                rep.live_error = str(e)

    return rep