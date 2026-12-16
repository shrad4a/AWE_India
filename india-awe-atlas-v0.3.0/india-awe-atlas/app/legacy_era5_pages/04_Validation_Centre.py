from components.common import caveat, page, state
from components import plots
from components.maps import india_map

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from awe_atlas.atmospheric.coordinates import haversine_m
from awe_atlas.data_acquisition import igra
from awe_atlas.pipeline import load_profiles
from awe_atlas.utils.configuration import data_dir, load_default_config
from awe_atlas.validation.validation_reports import station_report

page("Validation Centre")
s = state()
vcfg = load_default_config()["validation"]

st.markdown("Reanalysis versus **NOAA IGRA v2.2** radiosondes (independent observations). Reanalysis is never treated as truth.")
cached = data_dir() / "raw" / "igra" / "igra2-station-list.txt"
if st.button("Fetch / refresh IGRA station list (NOAA NCEI)"):
    try:
        igra.fetch_station_list(force=True)
        st.success("Station list stored with provenance.")
    except Exception as e:  # noqa: BLE001
        st.error(str(e))
up = st.file_uploader("…or upload the official igra2-station-list.txt", type=["txt"])
if up is not None and not cached.exists():
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(up.getvalue())
if not cached.exists():
    st.info("No station list yet.")
    st.stop()

ind = igra.indian_stations(igra.parse_station_list(cached.read_text()))
ind["distance_km"] = haversine_m(s["site"]["lat"], s["site"]["lon"], ind["lat"], ind["lon"]) / 1000
ind = ind.sort_values("distance_km")
c1, c2 = st.columns([3, 2])
with c1:
    st_folium(india_map(stations=ind, selected=s["site"]), height=420, use_container_width=True, returned_objects=[])
with c2:
    st.dataframe(ind[["station_id", "name", "lat", "lon", "elevation_m", "first_year", "last_year", "n_obs", "distance_km"]].round(2),
                 hide_index=True, use_container_width=True, height=420)
st.caption(f"{len(ind)} IGRA stations with country code IN. Listed periods are station-record limits, not continuous coverage.")

sid = st.selectbox("Station", ind["station_id"].tolist())
row = ind[ind.station_id == sid].iloc[0]
local = sorted((data_dir() / "raw" / "igra").glob(f"{sid}-data*.zip"))
col = st.columns(3)
if col[0].button("Download station record (por)"):
    try:
        igra.fetch_station_data(sid, "por")
        st.rerun()
    except Exception as e:  # noqa: BLE001
        st.error(str(e))
sup = col[1].file_uploader("…or upload official station file (.zip/.txt)", type=["zip", "txt"])
if sup is not None:
    t = data_dir() / "raw" / "igra" / sup.name
    t.parent.mkdir(parents=True, exist_ok=True)
    if not t.exists():
        t.write_bytes(sup.getvalue())
    local = [t]
if not local:
    st.stop()


@st.cache_data(show_spinner="Parsing soundings…")
def load_station(path: str, elev: float):
    return igra.add_derived(igra.read_station_file(path), elev)


obs = load_station(str(local[-1]), float(row["elevation_m"]) if np.isfinite(row["elevation_m"]) else 0.0)
period = st.slider("Audit/validation period", 1990, 2026, (2015, 2024))
obs_p = obs[obs["obs_time_utc"].dt.year.between(*period)]
aud = igra.audit(obs_p, max_height_agl_m=3000)
st.subheader("Availability audit")
a1, a2, a3, a4 = st.columns(4)
a1.metric("Soundings", aud.get("n_soundings", 0))
a2.metric("Max gap [d]", f"{aud.get('max_gap_days') or 0:.0f}")
a3.metric("Gaps > 7 d", aud.get("n_gaps_over_7_days", 0))
a4.metric("Missing wind fraction", f"{aud.get('missing_wind_fraction', np.nan):.2f}")
st.json({k: aud[k] for k in ("soundings_per_year", "soundings_by_nominal_hour_utc", "flag_counts") if k in aud})

if not s["profile_files"]:
    st.info("Load reanalysis profiles for the station's location to validate (set the site to the station coordinates).")
    st.stop()
dist = haversine_m(s["site"]["lat"], s["site"]["lon"], row["lat"], row["lon"]) / 1000
if dist > 30:
    st.warning(f"Selected site is {dist:.0f} km from the station. Acquire reanalysis at the station coordinates for a matched comparison.")
model = load_profiles([Path(p) for p in s["profile_files"]])
if st.button("Run validation", type="primary"):
    reps = {}
    for src_name, g in model.groupby("source"):
        reps[src_name] = station_report(g[g["qc_flag"] == 0], obs_p, sid, src_name, {**vcfg, "max_height_agl_m": 3000})
    s["validation"] = {k: {kk: vv for kk, vv in v.items() if kk != "pairs"} for k, v in reps.items()}
    for src_name, r in reps.items():
        st.subheader(f"{src_name} vs IGRA {sid}")
        st.caption(r["comparison_type"])
        st.json(r["matching"])
        if r["pairs"].empty:
            st.warning(r.get("conclusion", "no matches"))
            continue
        o = r["overall"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("n pairs (soundings)", f"{o['speed']['n']} ({o['n_soundings']})")
        m2.metric("Speed bias [m s⁻¹]", f"{o['speed']['mbe']:.2f}", help=f"95% CI {o['speed'].get('mbe_ci95')}")
        m3.metric("Speed RMSE [m s⁻¹]", f"{o['speed']['rmse']:.2f}")
        m4.metric("Direction MAE [°]", f"{o['direction']['mae_deg']:.1f}")
        st.caption(o.get("ci_method", ""))
        p = r["pairs"]
        v1, v2 = st.columns(2)
        v1.plotly_chart(plots.scatter_1to1(p.spd_obs.to_numpy(), p.spd_mod.to_numpy(), src_name), use_container_width=True)
        bh = r["by_height"]
        if not bh.empty:
            v2.plotly_chart(plots.xy(bh["speed_rmse"], {"RMSE": bh["group"]}, "Speed RMSE [m s⁻¹]", "Height bin AGL [m]",
                                     "Error vs altitude"), use_container_width=True)
        st.dataframe(bh, hide_index=True, use_container_width=True)
        st.dataframe(r["by_season"], hide_index=True, use_container_width=True)
caveat("Matching: nearest reanalysis hour within the tolerance, model interpolated (ln z) to observed heights, no extrapolation; "
       "balloon drift ignored (launch position). Point-vs-grid-box representativeness is part of the 'error'.")
