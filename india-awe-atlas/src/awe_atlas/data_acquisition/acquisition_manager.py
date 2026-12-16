"""Source-availability assessment for the UI 'source availability panel'.

Status vocabulary: available | authentication_required | manual_import_required |
                   temporarily_unavailable | not_assessed
Checks are lightweight (dependency presence, credential presence, optional reachability probe).
Nothing here downloads data.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from awe_atlas.utils.configuration import data_dir, load_data_sources

STATUS = ("available", "authentication_required", "manual_import_required", "temporarily_unavailable", "not_assessed")


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def _probe(url: str, timeout: float = 8.0) -> tuple[bool, str]:
    import requests
    try:
        r = requests.head(url, timeout=timeout, allow_redirects=True)
        return r.status_code < 400, f"HTTP {r.status_code}"
    except Exception as e:  # noqa: BLE001
        return False, type(e).__name__


def assess_sources(probe_network: bool = False) -> list[dict]:
    src = load_data_sources()
    out = []

    def add(key, status, detail):
        e = src.get(key, {})
        out.append(dict(key=key, name=e.get("name", key), provider=e.get("provider", ""), status=status, detail=detail))

    deps_arco = all(_has(m) for m in ("xarray", "zarr", "gcsfs"))
    add("era5_arco_pressure_levels", "not_assessed" if deps_arco else "temporarily_unavailable",
        "anonymous GCS access; run the pilot to verify" if deps_arco else "missing xarray/zarr/gcsfs")
    add("era5_arco_model_levels", "not_assessed" if deps_arco else "temporarily_unavailable",
        "requires L137 coefficient table as well")
    cds_cred = (Path.home() / ".cdsapirc").exists() or bool(os.environ.get("CDSAPI_KEY"))
    add("era5_cds", "available" if (cds_cred and _has("cdsapi")) else "authentication_required",
        "credentials found" if cds_cred else "create ~/.cdsapirc or set CDSAPI_URL/CDSAPI_KEY")
    l137 = data_dir() / "reference" / "era5_l137_ab.csv"
    add("l137_coefficients", "available" if l137.exists() else "manual_import_required",
        str(l137) if l137.exists() else "save ECMWF L137 table to data/reference/era5_l137_ab.csv")
    netrc = Path.home() / ".netrc"
    ed = (netrc.exists() and "urs.earthdata.nasa.gov" in netrc.read_text()) or bool(os.environ.get("EARTHDATA_USERNAME"))
    add("merra2_m2i3nvasm", "available" if ed else "authentication_required",
        "Earthdata credentials found" if ed else "NASA Earthdata login required")
    igra_local = (data_dir() / "raw" / "igra" / "igra2-station-list.txt").exists()
    if igra_local:
        add("igra2", "available", "station list cached locally")
    elif probe_network:
        ok, msg = _probe(src["igra2"]["station_list_url"])
        add("igra2", "available" if ok else "temporarily_unavailable", msg)
    else:
        add("igra2", "not_assessed", "anonymous HTTPS; not yet probed")
    gis_dir = data_dir() / "gis"
    for key, sub in (("copernicus_dem", "dem"), ("esa_worldcover", "worldcover"), ("wdpa", "wdpa"),
                     ("airspace_india", "airspace"), ("grid_infrastructure", "grid"), ("admin_boundaries", "admin")):
        d = gis_dir / sub
        has = d.exists() and any(p.suffix.lower() in (".tif", ".tiff", ".gpkg", ".geojson", ".json", ".shp", ".parquet")
                                 for p in d.rglob("*"))
        add(key, "available" if has else "manual_import_required", str(d) if has else f"place files in {d}")
    return out
