from components.common import caveat, page, state
from components.maps import era5_cell, india_map, merra2_cell

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from awe_atlas.data_acquisition.acquisition_manager import assess_sources
from awe_atlas.data_acquisition.igra import indian_stations, parse_station_list
from awe_atlas.utils.configuration import data_dir
from awe_atlas.utils.provenance import list_experiments, read_manifest

page("India AWE Overview")
s = state()

stations = None
cached = data_dir() / "raw" / "igra" / "igra2-station-list.txt"
if cached.exists():
    stations = indian_stations(parse_station_list(cached.read_text()))

c1, c2 = st.columns([3, 2])
with c1:
    m = india_map(sites=s["sites"], stations=stations, selected=s["site"],
                  grid_cells=[era5_cell(s["site"]["lat"], s["site"]["lon"]), merra2_cell(s["site"]["lat"], s["site"]["lon"])])
    st_folium(m, height=560, use_container_width=True, returned_objects=[])
    if stations is None:
        st.caption("Radiosonde stations appear after the IGRA station list is fetched (Validation Centre).")
with c2:
    st.subheader("Source availability")
    probe = st.checkbox("Probe network reachability (IGRA)", value=False)
    av = pd.DataFrame(assess_sources(probe_network=probe))
    st.dataframe(av[["name", "status", "detail"]], hide_index=True, use_container_width=True)
    st.subheader("Processing status")
    man = read_manifest()
    st.metric("Provenance records", len(man))
    st.metric("Experiments", len(list_experiments()))
    if man:
        st.dataframe(pd.DataFrame(man)[["retrieval_timestamp", "dataset_name", "acquisition_method", "local_path"]].tail(15),
                     hide_index=True, use_container_width=True)

st.subheader("Data-quality warnings")
warn = []
if not s["profile_files"]:
    warn.append("No atmospheric profiles loaded for the selected site.")
if any(r["status"] in ("authentication_required", "manual_import_required") for r in assess_sources()):
    warn.append("Some sources need credentials or manual import (see availability table).")
for w in warn:
    st.warning(w)
caveat("Grid cells drawn on the map: ARCO-ERA5 0.25° (regridded) and MERRA-2 0.5°×0.625°. A grid-cell value is an "
       "area-representative model estimate, not a point measurement.")
