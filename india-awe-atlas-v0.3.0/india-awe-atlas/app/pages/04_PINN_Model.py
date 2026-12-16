from components.common import caveat, page, state
from components import plots

import numpy as np
import pandas as pd
import streamlit as st

from awe_atlas.ml import pinn_profile as pp
from awe_atlas.ml.profile_dataset import load_training_table
from awe_atlas.utils.configuration import output_dir

page("PINN Wind-Profile Model")
state()
st.markdown("""
The PINN predicts how wind changes with height, **U(z)/U(150 m)**, anywhere in India.
- **Trained on:** IGRA radiosonde profiles (real measurements)
- **Physics built in:** exact match to NIWE at 150 m, zero wind at the ground, surface-layer (log-law) similarity, realistic shear limits
- **Tested on:** stations it never saw (leave-stations-out), against simple power laws and against the same network *without* physics (ablation)
""")
tab = load_training_table()
if tab is None or tab.empty:
    st.info("No training table yet — build it on the 'IGRA Data' page.")
    st.stop()
st.caption(f"Training data: {len(tab)} rows, {tab['station_id'].nunique()} stations")

c1, c2, c3 = st.columns(3)
epochs = c1.number_input("Epochs", 500, 20000, 3000, 500)
lam = c2.number_input("Physics weight λ", 0.0, 10.0, 0.05, 0.01, format="%.3f")
folds = c3.number_input("Cross-validation folds (by station)", 3, 10, 5)
if st.button("Train + cross-validate", type="primary"):
    with st.spinner("Training (cross-validation trains several models; ~1–5 minutes)…"):
        res = pp.train_and_save(tab, pp.PINNConfig(epochs=int(epochs), lambda_phys=float(lam)), int(folds))
    st.success(f"Model saved: {res['path']}")

mp = output_dir() / "pinn" / "pinn_profile_model.npz"
if not mp.exists():
    st.stop()
model = pp.PINNProfile.load(mp)
m = model.meta
st.subheader("Held-out accuracy (stations never seen in training)")
summ = pd.DataFrame(m.get("cv_summary", []))
if len(summ):
    st.dataframe(summ.round(4), hide_index=True, use_container_width=True)
    st.markdown(f"**Does physics help?** PINN beat the no-physics network in **{m.get('physics_helps_in_folds')}** folds.  "
                f"**Fitted global power-law exponent:** {m.get('fitted_global_alpha', float('nan')):.3f}")
    best = summ.loc[summ["rmse_ratio"].idxmin(), "model"]
    if best != "PINN":
        st.warning(f"On held-out stations the best model is **{best}**, not the PINN. Report this honestly; the map can use "
                   "the baseline instead.")
hist = pd.DataFrame(model.history)
if len(hist):
    st.plotly_chart(plots.xy(hist["epoch"], {"data loss": hist["L_data"], "surface-layer physics loss": hist["L_surface_layer"]},
                             "Epoch", "Loss [–]", "Training history (final model)"), use_container_width=True)

st.subheader("Check one station")
name = st.selectbox("Station", sorted(tab["name"].unique()))
d = tab[tab["name"] == name].sort_values("height_m")
z = np.array([30, 50, 75, 100, 150, 200, 250, 300, 400, 500, 600, 800, 1000], float)
r_p = model.ratio(np.full(z.shape, d["lat"].iloc[0]), np.full(z.shape, d["lon"].iloc[0]), np.full(z.shape, d["elev_m"].iloc[0]), z)
a = m.get("fitted_global_alpha", 1 / 7)
f = plots.xy(d["ratio"], {"IGRA observed": d["height_m"]}, "U(z)/U(150 m) [–]", "Height above ground [m]", f"{name}", mode="markers")
f.add_scatter(x=r_p, y=z, mode="lines", name="PINN")
f.add_scatter(x=(z / 150) ** a, y=z, mode="lines", name=f"power law α={a:.2f}", line=dict(dash="dot"))
st.plotly_chart(f, use_container_width=True)
st.caption("This station may have been in the final model's training set; use the cross-validation table for honest accuracy.")
caveat("Climatological ratio only (no hourly profiles). IGRA samples two times of day, so night-time low-level jets may be "
       "under-represented. Accuracy far from any station is uncertain; the physical prototype is the independent test.")
