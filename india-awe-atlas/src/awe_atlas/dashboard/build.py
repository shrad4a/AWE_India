"""One-off data preparation for the dashboard (run after the held-out E3 run).

Reads   outputs/e3/<config>/heldout_train<A>_test<B>/cell_results.csv      the atlas (per-cell annual-weighted results)
        data/raw/era5/<B>/era5_sl_<B>.nc                                     static fields of each cell (elevation, roughness, BLH)
        data/gis/wdpa/**/*polygons.shp                                       protected areas (only when they have to be rebuilt)
        the kite configuration                                               power tables for the live forecast
Writes  outputs/dashboard/{atlas_cells.csv, power_tables.npz, meta.json, protected_areas.geojson, protected_display.geojson}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from awe_atlas.dashboard import boundary
from awe_atlas.dashboard import data as D
from awe_atlas.dashboard.gis import Protected, build_protected, polygon_files
from awe_atlas.dashboard.live import PowerTables
from awe_atlas.utils.configuration import data_dir, output_dir

G0 = 9.80665
WIND_GRID = np.arange(0.0, 35.01, 0.5)
RHO_GRID = np.array([0.55, 0.7, 0.85, 1.0, 1.15, 1.3])


def static_fields(sl_path, lats, lons) -> pd.DataFrame:
    """Elevation [km], mean log10 roughness and mean boundary-layer height [m] of the ERA5 cell nearest to each point."""
    import xarray as xr
    sl = xr.open_dataset(sl_path)
    tdim = [d for d in sl["z"].dims if d not in ("latitude", "longitude")]
    la, lo = xr.DataArray(np.asarray(lats), dims="c"), xr.DataArray(np.asarray(lons), dims="c")
    pick = dict(latitude=la, longitude=lo, method="nearest")
    z = sl["z"].mean(tdim).sel(**pick).values
    z0 = np.log10(np.maximum(sl["fsr"], 1e-4)).mean(tdim).sel(**pick).values
    blh = np.exp(np.log(np.maximum(sl["blh"], 20.0)).mean(tdim).sel(**pick).values)
    return pd.DataFrame({"elev_km": z / G0 / 1000.0, "log10_z0": z0, "blh_default_m": blh})


def percentile_among(x: pd.Series, eligible: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=x.index)
    r = x[eligible].rank(pct=True) * 100.0
    out[eligible] = r
    return out


def make_tables(cfg, altitudes, config_id: str) -> PowerTables:
    from awe_atlas.awe.pumping_cycle import CycleParams, power_table
    P, used = [], []
    for a in altitudes:
        try:
            p = CycleParams.from_config(cfg, operating_altitude_m=float(a))
        except ValueError:
            continue
        P.append(power_table(p, WIND_GRID, RHO_GRID)["P_cycle_W"])
        used.append(a)
    if not used:
        raise ValueError("no feasible altitude for this configuration")
    return PowerTables(np.array(used, float), WIND_GRID, RHO_GRID, np.array(P), float(cfg.values()["rated_power_W"]), config_id)


def build(config_id="e4-tud-20kw-25m2", train="all-but-2025", test="2025", wdpa_dir=None, rebuild_gis=False, verbose=True) -> dict:
    from awe_atlas.awe.configurations import load_configurations
    held = output_dir() / "e3" / config_id / f"heldout_train{train}_test{test}"
    if not (held / "cell_results.csv").exists():
        raise FileNotFoundError(f"{held / 'cell_results.csv'} not found. Run first:\n"
                                f"  python scripts/awe_cli.py validate --years 2023 2024 {test} --holdout {test}\n"
                                f"  python scripts/awe_cli.py e3-heldout --train {train} --test {test}")
    cells = pd.read_csv(held / "cell_results.csv")
    hmeta = json.loads((held / "summary.json").read_text())
    if verbose:
        print(f"[dashboard] {len(cells)} atlas cells from {held}")
    from awe_atlas.era5pinn import dataset as ds
    f = D.files()
    cells["evaluated"] = True

    # India's outline: clips the grid and draws the border. Cells of the grid that lie inside India but were not evaluated (terrain too
    # high for the pressure-level data) are added as "not evaluated" so the map shows them as such instead of leaving holes.
    have_boundary = boundary.ensure_boundary(f["boundary"], verbose=verbose)
    sl_path = ds.year_files(test)[1]
    if have_boundary:
        import xarray as xr
        with xr.open_dataset(sl_path) as sl:
            lat_all, lon_all = sl["latitude"].values, sl["longitude"].values
        stride = int(hmeta.get("stride") or 1)
        LA, LO = np.meshgrid(lat_all[::stride], lon_all[::stride], indexing="ij")
        LA, LO = LA.ravel(), LO.ravel()
        inside = boundary.inside_mask(LA, LO, f["boundary"])
        grid = pd.DataFrame({"lat": LA[inside], "lon": LO[inside]})
        _k = lambda d: (np.round(d["lat"].to_numpy() * 100).astype(int) * 100000 + np.round(d["lon"].to_numpy() * 100).astype(int))
        missing = grid[~np.isin(_k(grid), _k(cells))].copy()
        missing["evaluated"] = False
        cells = pd.concat([cells, missing], ignore_index=True)
        if verbose:
            print(f"[dashboard] India grid cells: {int(inside.sum())}; evaluated {int(cells['evaluated'].sum())}, "
                  f"not evaluated (terrain above the pressure-level data) {len(missing)}")
    st = static_fields(sl_path, cells["lat"], cells["lon"])
    cells = pd.concat([cells, st], axis=1)

    # protected areas
    wdpa_dir = Path(wdpa_dir) if wdpa_dir else data_dir() / "gis" / "wdpa"
    gis_info, prot = {}, None
    if rebuild_gis or not f["protected"].exists():
        if polygon_files(wdpa_dir):
            gis_info = build_protected(wdpa_dir, f["protected"].parent, verbose=verbose)
        else:
            print(f"[dashboard] WARNING: no WDPA polygons under {wdpa_dir}; the protected-area layer and flags will be empty")
    if f["protected"].exists():
        prot = Protected(f["protected"])
        hits = prot.flag(cells["lat"], cells["lon"])
        cells["protected"] = [h is not None for h in hits]
        cells["protected_name"] = [h["name"] if h else "" for h in hits]
        cells["protected_desig"] = [h["desig"] if h else "" for h in hits]
        cells["protected_iucn"] = [h["iucn"] if h else "" for h in hits]
        if not gis_info and (f["protected"].parent / "protected_info.json").exists():
            gis_info = json.loads((f["protected"].parent / "protected_info.json").read_text())
    else:
        cells["protected"], cells["protected_name"], cells["protected_desig"], cells["protected_iucn"] = False, "", "", ""

    cells["in_india"] = True
    if have_boundary:
        cells["in_india"] = boundary.inside_mask(cells["lat"], cells["lon"], f["boundary"])
        if verbose:
            print(f"[dashboard] boundary mask: {int(cells['in_india'].sum())} of {len(cells)} cells inside India")

    elig = (~cells["protected"]) & cells["in_india"] & cells["evaluated"]
    for key in (D.MODEL_KEY, D.REF_KEY):
        cells[f"pct_{key}"] = percentile_among(cells[f"CF_{key}"], elig)
    cells.to_csv(f["cells"], index=False)

    # power tables for the live forecast (same altitudes, grids and configuration as the E3 run)
    cfg = load_configurations()[config_id]
    tabs = make_tables(cfg, hmeta["altitudes_m"], config_id)
    tabs.save(f["tables"])

    meta = {"config_id": config_id, "rated_power_W": tabs.rated_W, "altitudes_m": tabs.altitudes.tolist(), "train": str(train), "test": str(test),
            "pinn_model": f"era5_pinn_tr{train}", "nn_model": f"era5_nn_nophysics_tr{train}", "n_cells": int(cells["evaluated"].sum()), "n_cells_not_evaluated": int((~cells["evaluated"]).sum()),
            "n_cells_protected": int(cells["protected"].sum()), "n_cells_in_india": int(cells["in_india"].sum()),
            "boundary_mask_used": bool(have_boundary), "heldout_dir": str(held), "season_weights": hmeta.get("season_weights"),
            "season_days": hmeta.get("season_days"), "n_days": hmeta.get("n_days"), "stride": hmeta.get("stride"),
            "evidence": hmeta.get("evidence"), "uses_assumptions": hmeta.get("uses_assumptions"), "gis": gis_info,
            "built_utc": pd.Timestamp.now("UTC").isoformat(timespec="seconds")}
    f["meta"].write_text(json.dumps(meta, indent=2, default=str))
    if verbose:
        print(f"[dashboard] {meta['n_cells_protected']} of {meta['n_cells']} cells lie inside protected areas")
        print(f"[dashboard] wrote {f['cells'].parent}")
    return meta
