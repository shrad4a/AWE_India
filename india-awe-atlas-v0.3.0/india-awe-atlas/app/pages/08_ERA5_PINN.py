from components.common import caveat, page, state

import json

import pandas as pd
import streamlit as st

from awe_atlas.utils.configuration import output_dir

page("ERA5 PINN (experiment E2)")
state()
d = output_dir() / "era5_pinn"
st.markdown("""
**Task:** from the ERA5 100 m wind and the local atmospheric state (stability, boundary-layer height, roughness,
elevation, time of day, season), predict the wind vector at every height 10–1500 m, including **negative shear**
and **veer**. **Tested** on ERA5 profiles from regions *and* days never used in training, against the 1/7 power law,
a stability-class power law and the same network without physics.
Run `windows\\train-era5-pinn.bat` to train.
""")
if not (d / "summary.json").exists():
    st.info("Not trained yet.")
    st.stop()
s = json.loads((d / "summary.json").read_text())
res = pd.read_csv(d / "test_results.csv")
c1, c2, c3 = st.columns(3)
c1.metric("Best model, 150–500 m", s["best_model_AWE_band"])
c2.metric("ERA5 PINN RMSE (150–500 m)", f"{s['rmse_AWE_band_ms'].get('ERA5 PINN', float('nan')):.3f} m/s")
c3.metric("Physics gain vs no-physics NN", f"{s['physics_vs_ablation_ms']:+.3f} m/s")
st.subheader("Held-out test results")
st.dataframe(res.round(3), hide_index=True, use_container_width=True)
st.subheader("Data")
st.json({"years": s["years"], "split (profiles)": s["split_profiles"], "data": s["data_stats"],
         "stability power-law exponents": s["stability_power_law_alphas"]})
caveat("Test 'truth' here is ERA5 itself (held-out regions and days). Independent validation against IGRA radiosondes "
       "and the physical prototype is the next step; reanalysis is never treated as ground truth in the paper.")
