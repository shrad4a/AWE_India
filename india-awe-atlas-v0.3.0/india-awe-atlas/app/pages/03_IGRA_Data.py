from components.common import caveat, page, state
from components import plots

import pandas as pd
import streamlit as st

from awe_atlas.data_acquisition import igra
from awe_atlas.ml import profile_dataset as pdset
from awe_atlas.utils.configuration import data_dir

page("IGRA Radiosondes (training & validation data)")
state()
st.markdown("NOAA IGRA v2.2 weather-balloon soundings at Indian stations are the **real measurements** used to train and "
            "test the PINN wind-profile model. No account needed.")

cached = data_dir() / "raw" / "igra" / "igra2-station-list.txt"
if not cached.exists():
    if st.button("1 · Download IGRA station list", type="primary"):
        try:
            igra.fetch_station_list(force=True)
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
    st.stop()

min_year = st.number_input("Use stations still reporting in or after", 2015, 2026, 2023)
st_act = pdset.active_indian_stations(int(min_year))
st.markdown(f"**{len(st_act)} active Indian stations**")
st.plotly_chart(plots.india_map(st_act["lat"], st_act["lon"], st_act["elevation_m"], "m", "Active IGRA stations (colour = elevation)",
                                hover=list(st_act["name"]), size=9), use_container_width=True)

c1, c2 = st.columns(2)
if c1.button("2 · Download all active stations (recent data since 2021)"):
    bar = st.progress(0.0)
    res = pdset.download_all(int(min_year), progress=lambda f, m: bar.progress(f, text=m))
    st.dataframe(res, hide_index=True, use_container_width=True)
gap = c2.number_input("Max gap between observed levels for interpolation [m]", 100, 1000, 400, 50)
if st.button("3 · Build PINN training table", type="primary"):
    bar = st.progress(0.0)
    tab, aud = pdset.build_training_table(int(min_year), max_gap_m=float(gap), progress=lambda f, m: bar.progress(f, text=m))
    st.success(f"{len(tab)} rows from {tab['station_id'].nunique() if len(tab) else 0} stations")
    st.dataframe(aud, hide_index=True, use_container_width=True)

tab = pdset.load_training_table()
if tab is not None and len(tab):
    st.subheader("Observed wind-profile ratios U(z)/U(150 m)")
    piv = tab.pivot_table(index="name", columns="height_m", values="ratio")
    st.plotly_chart(plots.lines_vs_height(piv, "U(z) / U(150 m) [–]", "Mean profile ratio by station (IGRA)"), use_container_width=True)
    st.dataframe(tab.round(3), hide_index=True, use_container_width=True)
caveat("Soundings are ~05:30 and ~17:30 IST only; low-level balloon winds are less precise; many stations are at airports. "
       "Levels are interpolated in ln(z) only between observed levels closer than the gap limit (no extrapolation).")
