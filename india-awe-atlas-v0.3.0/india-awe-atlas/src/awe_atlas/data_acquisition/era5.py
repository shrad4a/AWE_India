"""ERA5 acquisition and processing.

Acquisition routes (configs/data_sources.yaml):
  1. ARCO-ERA5 analysis-ready Zarr on Google Cloud (anonymous):
       - 37 pressure levels + surface fields  (pilot default; heights from geopotential directly)
       - 137 model levels (requires L137 a/b coefficients; heights by hydrostatic integration)
     Both stores are REGRIDDED to 0.25 deg; they are not the native ERA5 reduced-Gaussian grid.
  2. Copernicus CDS API (authentication required) — request builders below.
  3. Manual upload of NetCDF / Zarr produced by either route.

Downloads are spatially/temporally subset, chunked by day and resumable: each chunk is written to
data/raw/era5/<route>/<site>/<YYYYMMDD>.nc with a provenance sidecar; existing chunks are skipped.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from awe_atlas.atmospheric import vertical_reconstruction as vr
from awe_atlas.atmospheric.wind_profiles import build_harmonised_table
from awe_atlas.data_acquisition.common import MissingDependency, SourceUnavailable, log, require
from awe_atlas.utils.configuration import data_dir, load_data_sources
from awe_atlas.utils.provenance import ProvenanceRecord, write_provenance

# Candidate variable names: ARCO long names first, then CDS/GRIB short names.
VAR_CANDIDATES = {
    "u": ["u_component_of_wind", "u"],
    "v": ["v_component_of_wind", "v"],
    "t": ["temperature", "t"],
    "q": ["specific_humidity", "q"],
    "z": ["geopotential", "z"],
    "zs": ["geopotential_at_surface", "z_surface", "orography_geopotential"],
    "sp": ["surface_pressure", "sp"],
    "lnsp": ["logarithm_of_surface_pressure", "lnsp"],
    "blh": ["boundary_layer_height", "blh"],
    "u10": ["10m_u_component_of_wind", "u10"],
    "v10": ["10m_v_component_of_wind", "v10"],
    "u100": ["100m_u_component_of_wind", "u100"],
    "v100": ["100m_v_component_of_wind", "v100"],
    "gust": ["instantaneous_10m_wind_gust", "10m_wind_gust_since_previous_post_processing", "i10fg", "fg10"],
    "z0": ["forecast_surface_roughness", "surface_roughness", "fsr"],
    "lsm": ["land_sea_mask", "lsm"],
}
DIM_CANDIDATES = {
    "time": ["time", "valid_time"],
    "lat": ["latitude", "lat"],
    "lon": ["longitude", "lon"],
    "plev": ["level", "pressure_level", "isobaricInhPa"],
    "mlev": ["hybrid", "model_level", "level"],
}


@dataclass
class ResolvedNames:
    vars: dict[str, str] = field(default_factory=dict)
    dims: dict[str, str] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)


def resolve_names(ds, want_vars, want_dims) -> ResolvedNames:
    rn = ResolvedNames()
    names = set(ds.variables)
    for k in want_vars:
        hit = next((c for c in VAR_CANDIDATES[k] if c in names), None)
        if hit:
            rn.vars[k] = hit
        else:
            rn.missing.append(k)
    for k in want_dims:
        hit = next((c for c in DIM_CANDIDATES[k] if c in ds.dims or c in ds.coords), None)
        if hit:
            rn.dims[k] = hit
    return rn


def _open_arco(uri: str):
    xr = require("xarray")
    require("gcsfs")
    require("zarr")
    try:
        return xr.open_zarr(uri, chunks=None, storage_options=dict(token="anon"))
    except Exception as e:  # noqa: BLE001 - surface any remote error clearly
        raise SourceUnavailable(f"could not open ARCO-ERA5 store {uri}: {e}") from e


def _subset(ds, rn: ResolvedNames, lat: float, lon: float, half: float, t0, t1):
    la, lo, ti = rn.dims["lat"], rn.dims["lon"], rn.dims["time"]
    lon_vals = ds[lo].values
    lon_q = lon % 360.0 if lon_vals.max() > 180 else lon
    lat_mask = (ds[la] >= lat - half) & (ds[la] <= lat + half)
    lon_mask = (ds[lo] >= lon_q - half) & (ds[lo] <= lon_q + half)
    sub = ds.isel({la: np.where(lat_mask.values)[0], lo: np.where(lon_mask.values)[0]})
    return sub.sel({ti: slice(np.datetime64(t0), np.datetime64(t1))})


def _day_chunks(start: str, end: str):
    s = pd.Timestamp(start).tz_localize(None) if pd.Timestamp(start).tzinfo else pd.Timestamp(start)
    e = pd.Timestamp(end).tz_localize(None) if pd.Timestamp(end).tzinfo else pd.Timestamp(end)
    d = s.normalize()
    while d <= e:
        yield max(d, s), min(d + pd.Timedelta(hours=23), e)
        d += pd.Timedelta(days=1)


def site_tag(lat: float, lon: float) -> str:
    return f"lat{lat:+07.3f}_lon{lon:+08.3f}".replace("+", "p").replace("-", "m").replace(".", "d")


def download_arco_pilot(lat: float, lon: float, start: str, end: str, half_width_deg: float = 0.5,
                        route: str = "pressure_levels", max_pressure_hpa_top: float = 500.0,
                        model_levels: tuple[int, int] = (100, 137), out_root: Path | None = None,
                        progress=None) -> list[Path]:
    """Download a small ARCO-ERA5 subset, chunked by day, resumable. Returns written NetCDF paths.

    WARNING: the ARCO analysis-ready stores are chunked one GLOBAL field per time step, so this downloads
    whole-globe chunks even for a point (GBs per day). Prefer download_cds_pilot for single sites.

    route='pressure_levels': levels >= max_pressure_hpa_top (i.e. the lower troposphere) + surface fields.
    route='model_levels'   : contiguous model levels model_levels[0]..137 + surface fields from the
                             pressure-level store (surface pressure, surface geopotential).
    """
    src = load_data_sources()
    pl_uri = src["era5_arco_pressure_levels"]["uri"]
    ml_uri = src["era5_arco_model_levels"]["uri"]
    out_root = out_root or data_dir() / "raw" / "era5" / f"arco_{route}" / site_tag(lat, lon)
    out_root.mkdir(parents=True, exist_ok=True)

    pl = _open_arco(pl_uri)
    surf_keys = ["zs", "sp", "blh", "u10", "v10", "u100", "v100", "gust", "z0", "lsm"]
    rn_pl = resolve_names(pl, ["u", "v", "t", "q", "z"] + surf_keys, ["time", "lat", "lon", "plev"])
    if any(k in rn_pl.missing for k in ("zs", "sp")):
        raise SourceUnavailable(f"pressure-level store lacks surface fields {rn_pl.missing}")
    if route == "model_levels":
        ml = _open_arco(ml_uri)
        rn_ml = resolve_names(ml, ["u", "v", "t", "q"], ["time", "lat", "lon", "mlev"])
        if rn_ml.missing:
            raise SourceUnavailable(f"model-level store lacks variables {rn_ml.missing}; "
                                    f"available: {sorted(ml.data_vars)[:40]}")
    written = []
    chunks = list(_day_chunks(start, end))
    for i, (c0, c1) in enumerate(chunks):
        path = out_root / f"{c0:%Y%m%d}.nc"
        if path.exists() and path.with_name(path.name + ".provenance.json").exists():
            written.append(path)
            continue
        sub_pl = _subset(pl, rn_pl, lat, lon, half_width_deg, c0, c1)
        keep_surf = [rn_pl.vars[k] for k in surf_keys if k in rn_pl.vars]
        if route == "pressure_levels":
            plev = rn_pl.dims["plev"]
            sub_pl = sub_pl.sel({plev: sub_pl[plev] >= max_pressure_hpa_top})
            keep = [rn_pl.vars[k] for k in ("u", "v", "t", "q", "z")] + keep_surf
            out = sub_pl[keep].load()
            vertical = f"pressure levels >= {max_pressure_hpa_top} hPa"
        else:
            sub_ml = _subset(ml, rn_ml, lat, lon, half_width_deg, c0, c1)
            mlev = rn_ml.dims["mlev"]
            sub_ml = sub_ml.sel({mlev: slice(model_levels[0], model_levels[1])})
            out = sub_ml[[rn_ml.vars[k] for k in ("u", "v", "t", "q")]].load()
            surf = sub_pl[keep_surf].load()
            for v in surf.data_vars:
                out[v] = surf[v]
            vertical = f"model levels {model_levels[0]}-{model_levels[1]} (hybrid)"
        out.attrs.update(source_uri=pl_uri if route == "pressure_levels" else ml_uri, route=route,
                         note="ARCO-ERA5 0.25 deg regridded product; not native ERA5 grid")
        tmp = path.with_suffix(".nc.part")
        out.to_netcdf(tmp)
        tmp.replace(path)
        write_provenance(ProvenanceRecord(
            dataset_name="ERA5 (ARCO-ERA5)", provider="ECMWF/C3S via Google Research ARCO-ERA5",
            product_id=Path(pl_uri if route == "pressure_levels" else ml_uri).name, version=None,
            source_uri=pl_uri if route == "pressure_levels" else f"{ml_uri} + {pl_uri}",
            temporal_coverage={"start": str(c0), "end": str(c1)},
            spatial_coverage={"lat": lat, "lon": lon, "half_width_deg": half_width_deg},
            vertical_coverage=vertical, variables=list(out.data_vars),
            units={v: str(out[v].attrs.get("units", "")) for v in out.data_vars},
            original_resolution="0.25 deg regridded, hourly", acquisition_method="arco_zarr",
            processing_steps=["spatial/temporal subset", "no value modification"],
            licence="Copernicus licence; see ARCO-ERA5 README"), path)
        written.append(path)
        if progress:
            progress((i + 1) / len(chunks), f"{c0:%Y-%m-%d}")
        log.info("ERA5 chunk written %s", path)
    return written


# ------------------------------------------------------------------ CDS request builders
CDS_PL_DATASET = "reanalysis-era5-pressure-levels"
CDS_SL_DATASET = "reanalysis-era5-single-levels"
CDS_ML_DATASET = "reanalysis-era5-complete"


def cds_pressure_level_request(lat, lon, half, year, month, days, levels_hpa=(1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 700, 650, 600, 550, 500)):
    return {"product_type": ["reanalysis"], "variable": ["u_component_of_wind", "v_component_of_wind",
            "temperature", "specific_humidity", "geopotential"],
            "pressure_level": [str(l) for l in levels_hpa], "year": [str(year)], "month": [f"{month:02d}"],
            "day": [f"{d:02d}" for d in days], "time": [f"{h:02d}:00" for h in range(24)],
            "area": [lat + half, lon - half, lat - half, lon + half], "data_format": "netcdf",
            "download_format": "unarchived"}


def cds_single_level_request(lat, lon, half, year, month, days):
    return {"product_type": ["reanalysis"], "variable": ["surface_pressure", "geopotential",
            "boundary_layer_height", "10m_u_component_of_wind", "10m_v_component_of_wind",
            "100m_u_component_of_wind", "100m_v_component_of_wind", "instantaneous_10m_wind_gust",
            "forecast_surface_roughness", "land_sea_mask"],
            "year": [str(year)], "month": [f"{month:02d}"], "day": [f"{d:02d}" for d in days],
            "time": [f"{h:02d}:00" for h in range(24)], "area": [lat + half, lon - half, lat - half, lon + half],
            "data_format": "netcdf", "download_format": "unarchived"}


def cds_model_level_request(lat, lon, half, date_from: str, date_to: str, levelist="100/to/137",
                            param="130/131/132/133"):
    """MARS-style request for reanalysis-era5-complete (MARS tape archive; CDS API only).

    param: 130 t, 131 u, 132 v, 133 q on model levels; 129 z and 152 lnsp exist only on model level 1
    (request them separately with levelist='1'). 'grid' makes MARS interpolate the native grid to
    0.25 deg regular lat-lon (required for NetCDF output) — record this in provenance.
    """
    return {"class": "ea", "expver": "1", "stream": "oper", "type": "an", "levtype": "ml",
            "levelist": levelist, "param": param, "date": f"{date_from}/to/{date_to}",
            "time": "00/to/23/by/1", "grid": "0.25/0.25", "area": f"{lat + half}/{lon - half}/{lat - half}/{lon + half}",
            "format": "netcdf"}


def download_cds(dataset: str, request: dict, target: Path) -> Path:
    """Run a CDS request. Requires ~/.cdsapirc or CDSAPI_URL + CDSAPI_KEY environment variables."""
    cdsapi = require("cdsapi")
    import os
    if not (Path.home() / ".cdsapirc").exists() and not os.environ.get("CDSAPI_KEY"):
        from awe_atlas.data_acquisition.common import AuthenticationRequired
        raise AuthenticationRequired("CDS credentials not found. Register at https://cds.climate.copernicus.eu, "
                                     "accept the ERA5 licence, then create ~/.cdsapirc or set CDSAPI_URL/CDSAPI_KEY.")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return target
    c = cdsapi.Client()
    c.retrieve(dataset, request, str(target))
    write_provenance(ProvenanceRecord(dataset_name="ERA5", provider="ECMWF/C3S CDS", product_id=dataset,
                                      version=None, source_uri=f"cds:{dataset}", acquisition_method="cds_api",
                                      notes=str(request)), target)
    return target


def _expand_download(path: Path) -> list[Path]:
    """CDS may return a zip of several NetCDF files (e.g. mixed step types); extract next to it."""
    import zipfile
    with open(path, "rb") as fh:
        magic = fh.read(2)
    if magic != b"PK":
        return [path]
    out_dir = path.with_suffix("")
    out_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(path) as zf:
        zf.extractall(out_dir)
    return sorted(out_dir.glob("*.nc"))


def download_cds_pilot(lat: float, lon: float, start: str, end: str, half_width_deg: float = 0.5,
                       progress=None) -> list[Path]:
    """Server-side-subset ERA5 via the CDS API: pressure levels + single levels per month, merged.

    Much cheaper than ARCO for single sites: ARCO-ERA5 analysis-ready stores are chunked as one
    global field per time step, so a point time series requires downloading whole-globe chunks.
    Returns merged NetCDF paths in data/interim/era5/cds/<site>/ (raw downloads stay in data/raw).
    """
    xr = require("xarray")
    site = site_tag(lat, lon)
    raw_dir = data_dir() / "raw" / "era5" / "cds" / site
    out_dir = data_dir() / "interim" / "era5" / "cds" / site
    out_dir.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D")
    merged = []
    groups = list(days.to_series().groupby([days.year, days.month]))
    for i, ((y, m), dd) in enumerate(groups):
        dlist = [d.day for d in dd]
        tag = f"{y}{m:02d}_d{dlist[0]:02d}-{dlist[-1]:02d}"
        target = out_dir / f"merged_{tag}.nc"
        if target.exists():
            merged.append(target)
            continue
        pl = download_cds(CDS_PL_DATASET, cds_pressure_level_request(lat, lon, half_width_deg, y, m, dlist), raw_dir / f"pl_{tag}.nc")
        sl = download_cds(CDS_SL_DATASET, cds_single_level_request(lat, lon, half_width_deg, y, m, dlist), raw_dir / f"sl_{tag}.nc")
        ds_pl = xr.merge([xr.open_dataset(f) for f in _expand_download(pl)], compat="override")
        sl_parts = []
        for f in _expand_download(sl):
            d = xr.open_dataset(f)
            if "z" in d.data_vars:  # single-level 'z' is SURFACE geopotential; avoid clash with PL 'z'
                d = d.rename({"z": "geopotential_at_surface"})
            sl_parts.append(d)
        ds_sl = xr.merge(sl_parts, compat="override")
        drop = [c for c in ("expver", "number") if c in ds_sl.coords and c not in ds_pl.coords]
        ds = xr.merge([ds_pl, ds_sl.drop_vars(drop, errors="ignore")], compat="override", join="inner")
        ds.attrs.update(source="ERA5 via Copernicus CDS", note="merged pressure-level + single-level subsets")
        tmp = target.with_suffix(".nc.part")
        ds.load().to_netcdf(tmp)
        tmp.replace(target)
        write_provenance(ProvenanceRecord(dataset_name="ERA5 (CDS, merged PL+SL)", provider="ECMWF/C3S CDS",
                                          product_id=f"{CDS_PL_DATASET}+{CDS_SL_DATASET}", version=None,
                                          source_uri=f"{pl};{sl}", acquisition_method="cds_api",
                                          temporal_coverage={"year": int(y), "month": int(m), "days": dlist},
                                          spatial_coverage={"lat": lat, "lon": lon, "half_width_deg": half_width_deg},
                                          processing_steps=["merge PL+SL", "rename SL z -> geopotential_at_surface"]), target)
        merged.append(target)
        if progress:
            progress((i + 1) / len(groups), tag)
    return merged


def _mlev_dim(ds):
    return next((d for d in ("model_level", "hybrid", "level") if d in ds.dims), None)


def download_cds_model_level_pilot(lat: float, lon: float, start: str, end: str, half_width_deg: float = 0.5,
                                   first_level: int = 100, progress=None) -> list[Path]:
    """ERA5 model levels via CDS/MARS, one request pair per day (u,v,t,q on levels first_level..137;
    z and lnsp on level 1), merged per day into data/interim. Requests are queued on tape: expect
    minutes to hours per request."""
    xr = require("xarray")
    site = site_tag(lat, lon)
    raw_dir = data_dir() / "raw" / "era5" / "cds_ml" / site
    out_dir = data_dir() / "interim" / "era5" / "cds_ml" / site
    out_dir.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D")
    merged = []
    for i, d in enumerate(days):
        ds_str = f"{d:%Y-%m-%d}"
        target = out_dir / f"ml_merged_{d:%Y%m%d}.nc"
        if not target.exists():
            ml = download_cds(CDS_ML_DATASET, cds_model_level_request(lat, lon, half_width_deg, ds_str, ds_str,
                              levelist=f"{first_level}/to/137"), raw_dir / f"ml_{d:%Y%m%d}.nc")
            l1 = download_cds(CDS_ML_DATASET, cds_model_level_request(lat, lon, half_width_deg, ds_str, ds_str,
                              levelist="1", param="129/152"), raw_dir / f"lev1_z_lnsp_{d:%Y%m%d}.nc")
            ds_ml = xr.merge([xr.open_dataset(f) for f in _expand_download(ml)], compat="override")
            ds1 = xr.merge([xr.open_dataset(f) for f in _expand_download(l1)], compat="override")
            md = _mlev_dim(ds1)
            if md:  # z and lnsp live on level 1 only: drop the level dimension before merging
                ds1 = ds1.isel({md: 0}, drop=True)
            if "z" in ds1.data_vars:  # level-1 z in the ERA5 ML archive is the surface geopotential
                ds1 = ds1.rename({"z": "geopotential_at_surface"})
            ds = xr.merge([ds_ml, ds1], compat="override", join="inner")
            ds.attrs.update(source="ERA5 complete (MARS) via CDS", grid="interpolated by MARS to 0.25 deg regular lat-lon")
            tmp = target.with_suffix(".nc.part")
            ds.load().to_netcdf(tmp)
            tmp.replace(target)
            write_provenance(ProvenanceRecord(dataset_name="ERA5 model levels (CDS/MARS, merged)", provider="ECMWF/C3S CDS",
                                              product_id=CDS_ML_DATASET, version=None, source_uri=f"{ml};{l1}",
                                              acquisition_method="cds_api", temporal_coverage={"day": ds_str},
                                              spatial_coverage={"lat": lat, "lon": lon, "half_width_deg": half_width_deg},
                                              vertical_coverage=f"model levels {first_level}-137 (+ level-1 z, lnsp)",
                                              original_resolution="native T639/N320 interpolated by MARS to 0.25 deg",
                                              processing_steps=["merge", "level-1 z -> geopotential_at_surface"]), target)
        merged.append(target)
        if progress:
            progress((i + 1) / len(days), ds_str)
    return merged


L137_URL = "https://confluence.ecmwf.int/display/UDOC/L137+model+level+definitions"


def fetch_l137_table(target: Path | None = None) -> Path:
    """Download ECMWF's L137 definition page, parse (n, a, b) from its HTML table, validate, save CSV."""
    import html
    import re
    from awe_atlas.data_acquisition.common import http_get
    target = target or data_dir() / "reference" / "era5_l137_ab.csv"
    r = http_get(L137_URL, timeout=60)
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", r.text, flags=re.S | re.I):
        cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip().replace(",", "")
                 for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.S | re.I)]
        if len(cells) >= 3 and re.fullmatch(r"\d{1,3}", cells[0]):
            try:
                rows.append((int(cells[0]), float(cells[1]), float(cells[2])))
            except ValueError:
                continue
    df = pd.DataFrame(rows, columns=["n", "a", "b"]).drop_duplicates("n").sort_values("n")
    vr.validate_coefficients(df["a"].to_numpy(), df["b"].to_numpy(), expected_nlev=137)  # raises if wrong
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    write_provenance(ProvenanceRecord(dataset_name="ECMWF L137 hybrid coefficients", provider="ECMWF", product_id="L137",
                                      version=None, source_uri=L137_URL, acquisition_method="https+html_parse",
                                      quality_control={"validated": True, "n_half_levels": len(df)}), target)
    return target


# ------------------------------------------------------------------ processing to harmonised profiles
def open_any(path: str | Path):
    xr = require("xarray")
    p = Path(path)
    if p.is_dir() or p.suffix == ".zarr":
        return xr.open_zarr(p)
    return xr.open_dataset(p)


def _point(ds, rn: ResolvedNames, lat, lon, method="nearest"):
    la, lo = rn.dims["lat"], rn.dims["lon"]
    lon_q = lon % 360.0 if float(ds[lo].max()) > 180 else lon
    if method == "nearest":
        p = ds.sel({la: lat, lo: lon_q}, method="nearest")
        return p, dict(method="nearest", grid_lat=float(p[la]), grid_lon=float(p[lo]))
    p = ds.interp({la: lat, lo: lon_q}, method="linear")
    return p, dict(method="bilinear", grid_lat=lat, grid_lon=lon)


def process_pressure_level_file(path, lat, lon, method="nearest"):
    """ERA5 pressure-level NetCDF/Zarr -> (harmonised table, surface table, metadata)."""
    ds = open_any(path)
    rn = resolve_names(ds, ["u", "v", "t", "q", "z", "zs", "sp", "blh", "u10", "v10", "u100", "v100", "gust",
                            "z0", "lsm"], ["time", "lat", "lon", "plev"])
    for need in ("u", "v", "t", "z", "zs", "sp"):
        if need not in rn.vars:
            raise ValueError(f"{path}: required variable '{need}' not found (missing: {rn.missing})")
    p, meta = _point(ds, rn, lat, lon, method)
    plev = rn.dims["plev"]
    order = np.argsort(p[plev].values)  # ascending pressure = top -> bottom
    levels_hpa = p[plev].values[order]
    tdim = rn.dims["time"]
    get = lambda k: p[rn.vars[k]].transpose(tdim, plev).values[:, order]  # noqa: E731
    z = get("z")
    zs = p[rn.vars["zs"]].values
    zs = zs if np.ndim(zs) == 1 else np.broadcast_to(zs, (z.shape[0],))
    sp = p[rn.vars["sp"]].values
    z_agl, below = vr.pressure_level_heights_agl(z, zs, sp, levels_hpa * 100.0)
    u, v, t = get("u"), get("v"), get("t")
    q = get("q") if "q" in rn.vars else None
    u, v = np.where(below, np.nan, u), np.where(below, np.nan, v)
    times = pd.to_datetime(p[tdim].values)
    df = build_harmonised_table(times, lat, lon, "ERA5", levels_hpa, "pressure_level_hPa", z_agl, u, v,
                                p=np.broadcast_to(levels_hpa * 100.0, u.shape), t=t, q=q,
                                processing=f"ERA5 PL; {meta['method']} point; z_agl=geometric(z)-geometric(zs)")
    df.loc[below.ravel(), "qc_flag"] = 4  # QC_BELOW_GROUND
    surf = pd.DataFrame({"time_utc": times})
    for k in ("blh", "u10", "v10", "u100", "v100", "gust", "z0", "lsm", "sp"):
        if k in rn.vars:
            surf[k] = np.asarray(p[rn.vars[k]].values, dtype=float)
    chk = vr.check_heights(z_agl, top_to_bottom=True, max_lowest_m=2000.0)
    meta.update(vertical_check=chk.__dict__, missing_optional=rn.missing, source_file=str(path),
                n_below_ground=int(below.sum()))
    return df, surf, meta


def process_model_level_file(path, lat, lon, coeffs: vr.HybridCoefficients, method="nearest"):
    """ERA5 model-level file (u, v, t, q on contiguous levels ending at 137, plus sp or lnsp, and zs)."""
    ds = open_any(path)
    rn = resolve_names(ds, ["u", "v", "t", "q", "zs", "sp", "lnsp"], ["time", "lat", "lon", "mlev"])
    for need in ("u", "v", "t", "q", "zs"):
        if need not in rn.vars:
            raise ValueError(f"{path}: required variable '{need}' missing (missing: {rn.missing})")
    if "sp" not in rn.vars and "lnsp" not in rn.vars:
        raise ValueError(f"{path}: need surface pressure (sp) or its logarithm (lnsp)")
    p, meta = _point(ds, rn, lat, lon, method)
    mlev, tdim = rn.dims["mlev"], rn.dims["time"]
    levels = p[mlev].values.astype(int)
    order = np.argsort(levels)
    levels = levels[order]
    get = lambda k: p[rn.vars[k]].transpose(tdim, mlev).values[:, order]  # noqa: E731
    sp = p[rn.vars["sp"]].values if "sp" in rn.vars else np.exp(np.squeeze(p[rn.vars["lnsp"]].values))
    zs = np.asarray(p[rn.vars["zs"]].values, dtype=float)
    t, q = get("t"), get("q")
    zs_b = np.broadcast_to(zs, sp.shape) if zs.ndim == 0 else zs
    phi, pf = vr.geopotential_on_model_levels(t, q, sp, zs_b, coeffs, levels=levels)
    z_agl = vr.height_agl_from_geopotential(phi, zs_b)
    chk = vr.check_heights(z_agl, top_to_bottom=True, max_lowest_m=40.0)
    times = pd.to_datetime(p[tdim].values)
    df = build_harmonised_table(times, lat, lon, "ERA5", levels, "hybrid_model_level", z_agl, get("u"), get("v"),
                                p=pf, t=t, q=q, processing=f"ERA5 ML; hydrostatic integration ({coeffs.source}); "
                                f"{meta['method']} point")
    meta.update(vertical_check=chk.__dict__, coefficient_source=coeffs.source, source_file=str(path))
    return df, meta


def describe_dataset(path_or_uri: str) -> dict:
    """Metadata validation report (dims, variables, units) without loading data values."""
    try:
        ds = _open_arco(path_or_uri) if str(path_or_uri).startswith("gs://") else open_any(path_or_uri)
    except (MissingDependency, SourceUnavailable) as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "dims": {k: int(v) for k, v in ds.sizes.items()},
            "variables": {v: str(ds[v].attrs.get("units", "")) for v in ds.data_vars},
            "attrs": {k: str(v)[:200] for k, v in list(ds.attrs.items())[:20]}}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()
