"""NASA MERRA-2 M2I3NVASM (inst3_3d_asm_Nv, V5.12.4) acquisition and harmonisation.

Product facts (GES DISC collection description): 3-hourly instantaneous (00..21 UTC), 72 model layers
(lev=1 top, lev=72 lowest), 0.625 deg lon x 0.5 deg lat. Variables used: U, V, T, QV, OMEGA,
H (mid-layer height, m above sea level), PL (mid-layer pressure, Pa), PS, PHIS.

Access: NASA Earthdata Login. Either
  * ~/.netrc containing:  machine urs.earthdata.nasa.gov login <user> password <pass>
  * or environment variables EARTHDATA_USERNAME / EARTHDATA_PASSWORD
and authorise the "NASA GESDISC DATA ARCHIVE" application in your Earthdata profile.

Spatial subsetting uses the GES DISC OPeNDAP (Hyrax) server with a DAP2 index constraint and a
netCDF4 response. The constraint indices are computed from the documented MERRA-2 grid
(lat = -90 + 0.5 i, i = 0..360; lon = -180 + 0.625 j, j = 0..575). Verify the subset's coordinate values
after download — the processing step checks that returned lat/lon match the requested point.
MERRA-2 is an independent reanalysis, never ground truth.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from awe_atlas.atmospheric.vertical_reconstruction import check_heights, merra2_heights_agl
from awe_atlas.atmospheric.wind_profiles import build_harmonised_table
from awe_atlas.data_acquisition.common import AuthenticationRequired, SourceUnavailable, http_get, log, require
from awe_atlas.utils.configuration import data_dir, load_data_sources
from awe_atlas.utils.provenance import ProvenanceRecord, write_provenance

VARS = ["U", "V", "T", "QV", "OMEGA", "H", "PL", "PS", "PHIS"]


class EarthdataSession(requests.Session):
    """Keeps credentials across the redirect to urs.earthdata.nasa.gov (and only there)."""
    AUTH_HOST = "urs.earthdata.nasa.gov"

    def __init__(self, username: str | None = None, password: str | None = None):
        super().__init__()
        if username and password:
            self.auth = (username, password)

    def rebuild_auth(self, prepared_request, response):
        headers = prepared_request.headers
        url = prepared_request.url or ""
        if "Authorization" in headers:
            orig = requests.utils.urlparse(response.request.url).hostname
            new = requests.utils.urlparse(url).hostname
            if orig != new and new != self.AUTH_HOST and orig != self.AUTH_HOST:
                del headers["Authorization"]
        if self.auth is None:
            super().rebuild_auth(prepared_request, response)  # .netrc handling


def earthdata_session() -> EarthdataSession:
    u, p = os.environ.get("EARTHDATA_USERNAME"), os.environ.get("EARTHDATA_PASSWORD")
    netrc = Path.home() / ".netrc"
    if not (u and p) and not (netrc.exists() and "urs.earthdata.nasa.gov" in netrc.read_text()):
        raise AuthenticationRequired(
            "NASA Earthdata credentials not found. Register at https://urs.earthdata.nasa.gov, approve the "
            "'NASA GESDISC DATA ARCHIVE' application, then add a ~/.netrc entry for urs.earthdata.nasa.gov "
            "or set EARTHDATA_USERNAME and EARTHDATA_PASSWORD.")
    return EarthdataSession(u, p)


def grid_index(lat: float, lon: float) -> tuple[int, int]:
    lon = ((lon + 180.0) % 360.0) - 180.0
    return int(round((lat + 90.0) / 0.5)), int(round((lon + 180.0) / 0.625)) % 576


def file_name(day: pd.Timestamp, stream: str) -> str:
    return f"MERRA2_{stream}.inst3_3d_asm_Nv.{day:%Y%m%d}.nc4"


def opendap_subset_url(day: pd.Timestamp, stream: str, lat: float, lon: float, half_cells: int = 1,
                       lev_range: tuple[int, int] = (40, 71)) -> str:
    src = load_data_sources()["merra2_m2i3nvasm"]
    i, j = grid_index(lat, lon)
    i0, i1 = max(i - half_cells, 0), min(i + half_cells, 360)
    j0, j1 = max(j - half_cells, 0), min(j + half_cells, 575)
    l0, l1 = lev_range
    parts = []
    for v in VARS:
        if v in ("PS", "PHIS"):
            parts.append(f"{v}[0:7][{i0}:{i1}][{j0}:{j1}]")
        else:
            parts.append(f"{v}[0:7][{l0}:{l1}][{i0}:{i1}][{j0}:{j1}]")
    parts += ["time", f"lev[{l0}:{l1}]", f"lat[{i0}:{i1}]", f"lon[{j0}:{j1}]"]
    return f"{src['opendap_url']}/{day:%Y}/{day:%m}/{file_name(day, stream)}.nc4?{','.join(parts)}"


def download_pilot(lat: float, lon: float, start: str, end: str, progress=None) -> list[Path]:
    """Daily OPeNDAP subsets, resumable. Tries stream 400 then 401 (reprocessed months)."""
    src = load_data_sources()["merra2_m2i3nvasm"]
    sess = earthdata_session()
    out_dir = data_dir() / "raw" / "merra2" / f"lat{lat:.2f}_lon{lon:.2f}"
    out_dir.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D")
    written = []
    for n, day in enumerate(days):
        target = out_dir / f"{day:%Y%m%d}.nc4"
        if target.exists() and target.with_name(target.name + ".provenance.json").exists():
            written.append(target)
            continue
        err = None
        for stream in src["streams_to_try"]:
            url = opendap_subset_url(day, stream, lat, lon)
            try:
                r = http_get(url, timeout=300, session=sess)
                if not r.content.startswith(b"\x89HDF"):
                    raise SourceUnavailable(f"unexpected (non-netCDF4) response from {url[:120]}…")
                tmp = target.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.replace(target)
                write_provenance(ProvenanceRecord(
                    dataset_name="MERRA-2 inst3_3d_asm_Nv", provider="NASA GMAO / GES DISC", product_id="M2I3NVASM",
                    version="5.12.4", source_uri=url, temporal_coverage={"day": str(day.date())},
                    spatial_coverage={"lat": lat, "lon": lon}, vertical_coverage="lev 41-72 (0-based 40:71)",
                    variables=VARS, original_resolution="0.625 x 0.5 deg, 3-hourly", acquisition_method="opendap",
                    processing_steps=["OPeNDAP index subset"]), target)
                written.append(target)
                err = None
                break
            except AuthenticationRequired:
                raise
            except SourceUnavailable as e:
                err = e
        if err:
            log.error("MERRA-2 %s unavailable: %s", day.date(), err)
            raise err
        if progress:
            progress((n + 1) / len(days), f"{day:%Y-%m-%d}")
    return written


def process_file(path, lat: float, lon: float):
    """MERRA-2 subset/full file -> harmonised table (nearest grid column) + metadata."""
    xr = require("xarray")
    ds = xr.open_dataset(path)
    missing = [v for v in ("U", "V", "T", "H", "PHIS") if v not in ds]
    if missing:
        raise ValueError(f"{path}: MERRA-2 variables missing {missing}")
    lon_q = ((lon + 180) % 360) - 180
    p = ds.sel(lat=lat, lon=lon_q, method="nearest")
    if abs(float(p.lat) - lat) > 0.26 or abs(float(p.lon) - lon_q) > 0.32:
        raise ValueError(f"nearest MERRA-2 column ({float(p.lat)}, {float(p.lon)}) is not the requested point")
    order = np.argsort(p["lev"].values)  # lev ascending = top -> bottom
    g = lambda v: p[v].transpose("time", "lev").values[:, order] if v in p else None  # noqa: E731
    z_agl = merra2_heights_agl(g("H"), p["PHIS"].values)
    df = build_harmonised_table(pd.to_datetime(p["time"].values), lat, lon, "MERRA-2", p["lev"].values[order],
                                "merra2_model_layer", z_agl, g("U"), g("V"), p=g("PL"), t=g("T"), q=g("QV"),
                                processing="MERRA-2 M2I3NVASM; nearest column; z_agl=geometric(H*g0)-geometric(PHIS)")
    chk = check_heights(z_agl, top_to_bottom=True, max_lowest_m=150.0)
    return df, {"grid_lat": float(p.lat), "grid_lon": float(p.lon), "vertical_check": chk.__dict__,
                "source_file": str(path)}
