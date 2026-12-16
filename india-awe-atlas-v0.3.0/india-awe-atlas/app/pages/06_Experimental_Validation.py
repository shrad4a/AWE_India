from components.common import caveat, page, quantity, state
from components import plots

from pathlib import Path

import pandas as pd
import streamlit as st

from awe_atlas.atmospheric import wind_profiles as wp
from awe_atlas.experimental import flight_analysis, kite_import, sensor_processing
from awe_atlas.pipeline import load_profiles
from awe_atlas.utils.configuration import data_dir
from awe_atlas.utils.provenance import ProvenanceRecord, write_provenance

page("Experimental Validation")
s = state()
quantity("measured")
up = st.file_uploader("Kite flight CSV", type=["csv"])
if up is None:
    st.markdown("Expected variables (any subset): " + ", ".join(f"`{c}`" for c in kite_import.CANONICAL))
    st.stop()
raw = pd.read_csv(up)
st.dataframe(raw.head(), use_container_width=True)
guess = kite_import.guess_mapping(raw.columns)
st.subheader("Column mapping")
mapping, scales = {}, {}
cols = st.columns(4)
for i, canon in enumerate(kite_import.CANONICAL):
    with cols[i % 4]:
        opts = ["—"] + list(raw.columns)
        sel = st.selectbox(canon, opts, index=opts.index(guess[canon]) if canon in guess else 0, key=f"map_{canon}")
        if sel != "—":
            mapping[canon] = sel
            if canon != "time_utc":
                scales[canon] = st.number_input(f"scale {canon}", value=1.0, key=f"sc_{canon}", help="multiplicative unit conversion")
epoch = st.checkbox("Time column is Unix epoch seconds")
tz = st.text_input("Time zone of the time column (IANA)", "UTC")
p_ref = st.number_input("Launch reference pressure [Pa] (0 = use first samples)", value=0.0)
t_ref = st.number_input("Launch reference temperature [°C]", value=25.0)
if st.button("Process flight", type="primary"):
    try:
        d = data_dir() / "experimental"
        d.mkdir(parents=True, exist_ok=True)
        t = d / up.name
        if not t.exists():
            t.write_bytes(up.getvalue())
            write_provenance(ProvenanceRecord(dataset_name="experimental kite flight", provider="user", product_id=up.name,
                                              version=None, source_uri=f"upload:{up.name}", acquisition_method="manual_upload",
                                              notes=str(mapping)), t)
        df = kite_import.apply_mapping(raw, mapping, scales, epoch, tz)
        launch = {"p_ref_pa": p_ref, "t_ref_c": t_ref} if p_ref > 0 else None
        proc, qc = sensor_processing.process(df, launch)
        s["flight"] = {"summary": flight_analysis.summarise_flight(proc), "qc": qc, "file": str(t)}
        s["_flight_df"] = proc
    except ValueError as e:
        st.error(str(e))
if s.get("flight"):
    proc = s["_flight_df"]
    st.json(s["flight"]["summary"])
    a, b = st.columns(2)
    if "east_m" in proc:
        a.plotly_chart(plots.xy(proc["east_m"], {"track": proc["north_m"]}, "East [m]", "North [m]", "Ground track (GPS)", mode="lines"),
                       use_container_width=True)
    if proc.get("altitude_agl_m") is not None:
        b.plotly_chart(plots.xy(proc["time_utc"], {"altitude": proc["altitude_agl_m"]}, "Time [UTC]", "Altitude AGL [m]", "Altitude"),
                       use_container_width=True)
    if "tether_tension_N" in proc:
        st.plotly_chart(plots.xy(proc["time_utc"], {"tension": proc["tether_tension_N"]}, "Time [UTC]", "Tether tension [N]", "Tether load"),
                        use_container_width=True)
    st.subheader("Sensor quality")
    st.json(s["flight"]["qc"])
    if s["profile_files"]:
        model = load_profiles([Path(p) for p in s["profile_files"]])
        cmp, info = flight_analysis.compare_with_profiles(proc, model[model.qc_flag == 0])
        st.subheader("Comparison with atmospheric data (flown heights only)")
        st.json(info)
        if len(cmp):
            st.dataframe(cmp, hide_index=True, use_container_width=True)
caveat("A small-kite flight does not validate full-scale AWE annual energy and provides no evidence above the maximum altitude flown. "
       "GPS measures ground-relative motion; IMU signals are not turbulence measurements.")
