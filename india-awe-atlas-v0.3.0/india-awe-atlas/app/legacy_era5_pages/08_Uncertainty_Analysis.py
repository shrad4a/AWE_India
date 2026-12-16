from components.common import caveat, page, quantity, state
from components import plots

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from awe_atlas.atmospheric import wind_profiles as wp
from awe_atlas.awe.configurations import load_configurations
from awe_atlas.gis.site_screening import classify_feasibility, ScreeningResult
from awe_atlas.pipeline import load_profiles
from awe_atlas.uncertainty import monte_carlo
from awe_atlas.uncertainty.sensitivity import sensitivity_table
from awe_atlas.utils.configuration import load_default_config

page("Uncertainty and Sensitivity")
s = state()
cfg = load_default_config()
c = load_configurations()[s["awe_config_id"]]
if c.missing_required() or not s["profile_files"]:
    st.info("Requires a complete AWE configuration and loaded profiles.")
    st.stop()
quantity("modelled")
prof = load_profiles([Path(p) for p in s["profile_files"]])
src = st.selectbox("Dataset", sorted(prof["source"].unique()))
hmin, hmax = float(c.value("min_altitude_m")), float(c.value("max_altitude_m"))
cand = [h for h in cfg["atmosphere"]["analysis_heights_agl_m"] if hmin <= h <= hmax]
alts = st.multiselect("Altitudes [m]", cand, default=cand[:3])
n = st.slider("Monte Carlo samples", 50, 2000, int(cfg["uncertainty"]["n_samples"]), 50)
sd = st.number_input("Wind-speed scale factor SD (set from validation RMSE/bias) [–]", value=float(cfg["uncertainty"]["wind_speed_scale"]["sd"]))
seed = st.number_input("Random seed", value=int(cfg["uncertainty"]["random_seed"]))
if st.button("Run Monte Carlo", type="primary"):
    fh = wp.profiles_to_heights(prof[(prof.source == src) & (prof.qc_flag == 0)], alts)
    out = {}
    bar = st.progress(0.0)
    for i, h in enumerate(alts):
        d = fh[fh.height_agl_m == h].set_index("time_utc")
        rho = d["air_density_kgm3"] if d["air_density_kgm3"].notna().any() else 1.225
        out[h] = monte_carlo.run(c, d["wind_speed_ms"], rho, altitude_m=h, n=n, seed=int(seed),
                                 wind_scale_spec={"type": "normal", "mean": 1.0, "sd": sd, "low": 0.5, "high": 1.5})
        bar.progress((i + 1) / len(alts))
    s["mc"] = out
if s["mc"]:
    out = s["mc"]
    summ = pd.DataFrame({h: r["summary"] for h, r in out.items()}).T
    summ.index.name = "altitude_m"
    st.dataframe(summ.round(1), use_container_width=True)
    st.caption(next(iter(out.values()))["convention"])
    st.plotly_chart(plots.xy(summ.index, {"P90": summ["P90_kWh"] / 1000, "P50": summ["P50_kWh"] / 1000, "P10": summ["P10_kWh"] / 1000},
                             "Altitude [m]", "Long-term mean annual energy [MWh]", "Uncertainty by altitude"), use_container_width=True)
    hsel = st.selectbox("Altitude for detail [m]", list(out))
    r = out[hsel]
    st.plotly_chart(plots.histogram(r["samples"]["annual_energy_kWh"] / 1000, "Annual energy [MWh]", "Monte Carlo distribution",
                                    {"P90": r["summary"]["P90_kWh"] / 1000, "P50": r["summary"]["P50_kWh"] / 1000,
                                     "P10": r["summary"]["P10_kWh"] / 1000}), use_container_width=True)
    tab, r2 = sensitivity_table(r["samples"])
    st.subheader("Sensitivity")
    st.dataframe(tab.round(3), hide_index=True, use_container_width=True)
    st.caption(f"Linear-model R² = {r2:.2f}. SRC² shares are interpretable only when R² is high.")
    st.markdown(f"**Parameters held fixed (uncertainty understated):** {', '.join(r['fixed_parameters'])}")
    st.json(r["distributions"])
    best = max(out, key=lambda h: out[h]["summary"]["P50_kWh"])
    st.subheader("Altitude-ranking stability (common random numbers)")
    st.dataframe(monte_carlo.ranking_stability({f"{h:.0f} m": out[h]["samples"]["annual_energy_kWh"].to_numpy() for h in out}).round(3),
                 use_container_width=True)
    sc = s.get("screening")
    scr = ScreeningResult(**sc) if sc else ScreeningResult(not_assessed=["landcover", "protected_areas", "airspace"])
    fz = classify_feasibility(scr, True, out[best]["summary"]["P50_kWh"] * 1000 / 8766, c.uses_assumptions, bool(s.get("validation")))
    s["feasibility"] = fz
    st.subheader("Feasibility classification (under the selected assumptions)")
    st.markdown(f"### {fz['status']}")
    for reason in fz["reasons"]:
        st.write("• " + reason)
caveat("Parameter/wind-scale uncertainty only; interannual variability is shown separately on the Energy page and is not mixed in.")
