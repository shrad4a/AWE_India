from components.common import caveat, page, quantity, state
from components import plots

import pandas as pd
import streamlit as st

from awe_atlas.awe.configurations import load_configurations
from awe_atlas.niwe import reader
from awe_atlas.niwe.atlas import PowerLawProfile, compute_atlas, load_latest
from awe_atlas.utils.configuration import output_dir

page("AWE Site Map of India", "Main result · NIWE 150 m atlas + PINN wind profile + pumping-kite model")
s = state()

files = reader.find_files()
if not files:
    st.warning(f"No NIWE file yet. Put the NIWE 150 m atlas file into **{reader.niwe_dir()}** (see 'NIWE Data' page).")
    st.stop()

configs = load_configurations()
usable = [k for k, c in configs.items() if not c.missing_required()]
c1, c2, c3 = st.columns(3)
cid = c1.selectbox("AWE system", usable, index=usable.index(s["awe_config_id"]) if s["awe_config_id"] in usable else 0)
pinn_ok = (output_dir() / "pinn" / "pinn_profile_model.npz").exists()
opts = (["PINN (trained on IGRA)"] if pinn_ok else []) + ["150 m only (NIWE alone, no profile model)", "Power law 1/7 (baseline)"]
prof_choice = c2.selectbox("Wind above/below 150 m from", opts)
heights = c3.multiselect("Candidate kite heights [m]", [100, 150, 200, 250, 300, 400, 500, 600], default=[150, 200, 250, 300, 400, 500])
if not pinn_ok:
    st.info("PINN not trained yet → using NIWE at 150 m only or the baseline. Train it on the 'PINN Model' page.")

if st.button("Compute India map", type="primary"):
    profile = None
    hs = heights
    if prof_choice.startswith("PINN"):
        from awe_atlas.ml.pinn_profile import PINNProfile
        profile = PINNProfile.load()
    elif prof_choice.startswith("Power"):
        profile = PowerLawProfile()
    else:
        hs = [150]
    bar = st.progress(0.0, text="Reading NIWE file…")
    with st.spinner("Computing energy for every NIWE grid point (a few minutes for the full file)…"):
        res = compute_atlas(cid, hs, profile, progress=lambda i, n: bar.progress(min(0.99, (i + 1) / 40), text=f"{n:,} points processed"))
    bar.progress(1.0, text="done")
    st.success(f"Done: {res['meta']['rows_processed']:,} grid points. Experiment {res['experiment_id']}")

latest = load_latest()
if not latest:
    st.stop()
meta, cells, top = latest["meta"], latest["cells"], latest["top"]
quantity("modelled")
if meta.get("uses_assumed_parameters"):
    caveat("This AWE configuration contains analyst-ASSUMED parameters: the map ranks places correctly by wind, "
           "but absolute energy values are demonstrations until real kite parameters are entered.")
st.caption(f"Profile model: {meta['profile_model']} · heights {meta['heights_m']} m · {meta['rows_processed']:,} NIWE points · "
           f"cells {meta['cell_deg']}° · generated {meta['generated_utc']}")

metric = st.radio("Map colour", ["Mean modelled energy per cell (MWh/yr)", "Best grid point in cell (MWh/yr)",
                                 "Mean wind speed at 150 m (m/s)", "Median best height (m)"], horizontal=True)
col, lab = {"Mean modelled energy per cell (MWh/yr)": ("E_mean", "MWh/yr"), "Best grid point in cell (MWh/yr)": ("E_max", "MWh/yr"),
            "Mean wind speed at 150 m (m/s)": ("speed150_mean", "m/s"), "Median best height (m)": ("best_h_median", "m")}[metric]
val = cells[col] / (1000 if "MWh" in lab else 1)
st.plotly_chart(plots.india_map(cells["cell_lat"], cells["cell_lon"], val, lab, metric,
                                hover=[f"{a:.2f}N {b:.2f}E: {v:.1f} {lab}" for a, b, v in zip(cells.cell_lat, cells.cell_lon, val)]),
                use_container_width=True)

st.subheader("Top sites (best 500 m grid points)")
n = st.slider("Show", 10, 500, 50)
t = top.head(n).copy()
t["E_best_MWh"] = t["E_best_kWh"] / 1000
st.dataframe(t[["lat", "lon", "speed150", "k", "best_height_m", "E_best_MWh", "capacity_factor", "op_fraction"]].round(3),
             hide_index=True, use_container_width=True)
st.download_button("Download top sites (CSV)", top.to_csv(index=False).encode(), "awe_top_sites.csv")
st.download_button("Download map cells (CSV)", cells.to_csv(index=False).encode(), "awe_map_cells.csv")
caveat("Method: NIWE Weibull(k, A) at 150 m, scaled to each height by the profile model, integrated with the pumping-kite "
       "power curve. NIWE is a long-term average (no seasons/hours). Not screened for land use, airspace or protected areas "
       "unless done on the GIS page. Validate top sites with the physical prototype before claiming energy yields.")
