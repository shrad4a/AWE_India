from components.common import caveat, page, state
from components.maps import era5_cell, india_map, merra2_cell

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from awe_atlas.atmospheric.coordinates import in_india_bbox, validate_lat_lon
from awe_atlas.atmospheric import vertical_reconstruction as vr
from awe_atlas.data_acquisition import era5, merra2
from awe_atlas.data_acquisition.common import AuthenticationRequired, MissingDependency, SourceUnavailable
from awe_atlas.pipeline import list_processed, store_profiles
from awe_atlas.utils.configuration import data_dir, load_default_config
from awe_atlas.utils.provenance import ProvenanceRecord, write_provenance

page("Site Explorer")
s = state()
cfg = load_default_config()

c1, c2 = st.columns([2, 3])
with c1:
    name = st.text_input("Site name", s["site"]["name"])
    lat = st.number_input("Latitude [° N]", value=float(s["site"]["lat"]), format="%.4f", step=0.25)
    lon = st.number_input("Longitude [° E]", value=float(s["site"]["lon"]), format="%.4f", step=0.25)
    try:
        validate_lat_lon(lat, lon)
        if not in_india_bbox(lat, lon):
            st.warning("Outside the India bounding box used for subsetting (this is not a territorial test).")
        if st.button("Set as selected site", type="primary"):
            s["site"] = {"lat": lat, "lon": lon, "name": name}
            s["profile_files"] = []
            st.rerun()
        if st.button("Add to comparison list"):
            s["sites"].append({"lat": lat, "lon": lon, "name": name})
    except ValueError as e:
        st.error(str(e))
    st.markdown("**Grid association**")
    e5, m2 = era5_cell(lat, lon), merra2_cell(lat, lon)
    st.caption(e5[4])
    st.caption(m2[4])
with c2:
    out = st_folium(india_map(sites=s["sites"], selected=s["site"], grid_cells=[era5_cell(s["site"]["lat"], s["site"]["lon"])], zoom=6),
                    height=420, use_container_width=True)
    if out and out.get("last_clicked"):
        st.caption(f"Clicked: {out['last_clicked']['lat']:.4f}, {out['last_clicked']['lng']:.4f} — enter in the fields to use it.")

st.header("Atmospheric data for this site")
proc = [p for p in list_processed() if era5.site_tag(s["site"]["lat"], s["site"]["lon"]) in str(p)]
sel = st.multiselect("Processed profile files (harmonised)", [str(p) for p in proc], default=[p for p in s["profile_files"] if p in map(str, proc)])
if st.button("Use selected files"):
    s["profile_files"] = sel
    st.success(f"{len(sel)} file(s) in use")

tab2, tab1, tab3, tab4 = st.tabs(["ERA5 · CDS (recommended)", "ERA5 · ARCO (global chunks — slow for points)", "MERRA-2 · Earthdata", "Manual upload"])
with tab1:
    st.warning("ARCO-ERA5 stores are chunked as one GLOBAL field per hour: a point download transfers GBs per day. "
               "Use the CDS tab for single sites.")
    route = st.radio("Vertical route", ["pressure_levels", "model_levels"], horizontal=True,
                     help="Model levels need the ECMWF L137 coefficient table in data/reference/era5_l137_ab.csv")
    d0 = st.date_input("Start (UTC)", pd.Timestamp(cfg["pilot"]["start"]).date())
    d1 = st.date_input("End (UTC)", pd.Timestamp(cfg["pilot"]["end"]).date())
    if (pd.Timestamp(d1) - pd.Timestamp(d0)).days > 62:
        st.warning("Pilot limited to ≤ 62 days. Use scripts/download_era5.py for larger, resumable requests.")
    elif st.button("Download and process pilot"):
        bar = st.progress(0.0)
        try:
            files = era5.download_arco_pilot(s["site"]["lat"], s["site"]["lon"], str(d0), f"{d1} 23:00", route=route,
                                             progress=lambda f, m: bar.progress(f, text=m))
            dfs = []
            if route == "pressure_levels":
                for f in files:
                    dfs.append(era5.process_pressure_level_file(f, s["site"]["lat"], s["site"]["lon"])[0])
            else:
                coeffs = vr.load_l137_coefficients(data_dir() / "reference" / "era5_l137_ab.csv")
                for f in files:
                    dfs.append(era5.process_model_level_file(f, s["site"]["lat"], s["site"]["lon"], coeffs)[0])
            p = store_profiles(pd.concat(dfs), "ERA5", s["site"]["lat"], s["site"]["lon"], [str(f) for f in files],
                               [f"ARCO {route}", "nearest grid column", "harmonised"])
            s["profile_files"] = list(dict.fromkeys(s["profile_files"] + [str(p)]))
            st.success(f"Stored {p.name}")
        except (MissingDependency, SourceUnavailable, FileNotFoundError, ValueError) as e:
            st.error(f"ERA5 pilot failed: {e}")
with tab2:
    st.markdown("**Recommended for single sites.** Copernicus CDS subsets on the server (≈1 MB per site-week). "
                "Requires a CDS account and API token in `~/.cdsapirc` (see docs/data_sources.md).")
    c0 = st.date_input("CDS start (UTC)", pd.Timestamp(cfg["pilot"]["start"]).date(), key="c0")
    c1 = st.date_input("CDS end (UTC)", pd.Timestamp(cfg["pilot"]["end"]).date(), key="c1")
    with st.expander("Request preview (first month)"):
        st.json(era5.cds_pressure_level_request(s["site"]["lat"], s["site"]["lon"], 0.5, c0.year, c0.month, [c0.day]))
    if st.button("Download via CDS and process"):
        bar = st.progress(0.0)
        try:
            files = era5.download_cds_pilot(s["site"]["lat"], s["site"]["lon"], str(c0), str(c1),
                                            progress=lambda f, m: bar.progress(f, text=m))
            df = pd.concat([era5.process_pressure_level_file(f, s["site"]["lat"], s["site"]["lon"])[0] for f in files])
            p = store_profiles(df, "ERA5", s["site"]["lat"], s["site"]["lon"], [str(f) for f in files], ["CDS PL+SL", "harmonised"])
            s["profile_files"] = list(dict.fromkeys(s["profile_files"] + [str(p)]))
            st.success(f"Stored {p.name}")
        except Exception as e:  # noqa: BLE001
            st.error(f"CDS pilot failed: {e}")
with tab3:
    st.markdown("MERRA-2 M2I3NVASM daily OPeNDAP subsets (Earthdata login required).")
    m0 = st.date_input("MERRA-2 start", pd.Timestamp(cfg["pilot"]["start"]).date(), key="m0")
    m1 = st.date_input("MERRA-2 end", pd.Timestamp(cfg["pilot"]["end"]).date(), key="m1")
    if st.button("Download MERRA-2 pilot"):
        try:
            files = merra2.download_pilot(s["site"]["lat"], s["site"]["lon"], str(m0), str(m1))
            df = pd.concat([merra2.process_file(f, s["site"]["lat"], s["site"]["lon"])[0] for f in files])
            p = store_profiles(df, "MERRA-2", s["site"]["lat"], s["site"]["lon"], [str(f) for f in files], ["OPeNDAP subset", "harmonised"])
            s["profile_files"] = list(dict.fromkeys(s["profile_files"] + [str(p)]))
            st.success(f"Stored {p.name}")
        except AuthenticationRequired as e:
            st.error(str(e))
        except Exception as e:  # noqa: BLE001
            st.error(f"MERRA-2 pilot failed: {e}")
with tab4:
    kind = st.selectbox("File type", ["ERA5 pressure levels (NetCDF)", "ERA5 model levels (NetCDF)", "MERRA-2 M2I3NVASM (NetCDF4)"])
    up = st.file_uploader("Upload", type=["nc", "nc4", "netcdf"])
    if up is not None and st.button("Import upload"):
        raw_dir = data_dir() / "raw" / "uploads"
        raw_dir.mkdir(parents=True, exist_ok=True)
        target = raw_dir / up.name
        if target.exists():
            st.error("A raw file with this name already exists; raw data are immutable. Rename the file.")
        else:
            target.write_bytes(up.getvalue())
            write_provenance(ProvenanceRecord(dataset_name=kind, provider="user upload", product_id=up.name, version=None,
                                              source_uri=f"upload:{up.name}", acquisition_method="manual_upload"), target)
            try:
                la, lo = s["site"]["lat"], s["site"]["lon"]
                if kind.startswith("ERA5 pressure"):
                    df, _, meta = era5.process_pressure_level_file(target, la, lo); src = "ERA5"
                elif kind.startswith("ERA5 model"):
                    df, meta = era5.process_model_level_file(target, la, lo, vr.load_l137_coefficients(data_dir() / "reference" / "era5_l137_ab.csv")); src = "ERA5"
                else:
                    df, meta = merra2.process_file(target, la, lo); src = "MERRA-2"
                p = store_profiles(df, src, la, lo, [str(target)], ["manual upload", "harmonised"])
                s["profile_files"] = list(dict.fromkeys(s["profile_files"] + [str(p)]))
                st.success(f"Imported → {p.name}")
                st.json(meta.get("vertical_check", {}))
            except Exception as e:  # noqa: BLE001
                st.error(f"Import failed (raw file kept for inspection): {e}")

caveat("ARCO-ERA5 analysis-ready stores are regridded to 0.25°; they do not represent the native ERA5 grid. "
       "Pressure-level heights come from ERA5 geopotential; levels below the model surface are masked.")
