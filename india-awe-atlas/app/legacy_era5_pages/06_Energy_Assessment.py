from components.common import caveat, page, quantity, state
from components import plots

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from awe_atlas.awe.altitude import OBJECTIVES
from awe_atlas.awe.configurations import load_configurations
from awe_atlas.awe.energy import energy_timeseries, loss_breakdown, summarise_energy, theoretical_bounds
from awe_atlas.awe.pumping_cycle import CycleParams, cycle_performance
from awe_atlas.pipeline import run_site_analysis

page("Energy Assessment")
s = state()
c = load_configurations()[s["awe_config_id"]]
st.markdown(f"Configuration: **{c.name}**")
if c.missing_required():
    st.error(f"Configuration incomplete: {c.missing_required()}. Choose or complete one on the AWE Configuration page.")
    st.stop()
if c.uses_assumptions:
    caveat("Assumed-parameter demonstration: the numbers below illustrate the method, not a real system's yield.")

st.subheader("Modelled power curve")
quantity("modelled")
alt = st.slider("Operating altitude (mean kite height) [m]", float(c.value("min_altitude_m")), float(c.value("max_altitude_m")), 200.0, 25.0)
rho = st.number_input("Air density for the curve [kg m⁻³]", value=1.15)
p = CycleParams.from_config(c, operating_altitude_m=alt)
v = np.arange(0, 30.25, 0.25)
r = cycle_performance(p, v, rho)
tb = theoretical_bounds(rho, v, p)
st.plotly_chart(plots.xy(v, {"net cycle-average electrical power [modelled]": r["P_cycle_W"] / 1000,
                             "reel-out peak electrical power [modelled]": r["P_out_peak_W"] / 1000},
                         "Wind speed at operating altitude [m s⁻¹]", "Power [kW]", "Pumping-cycle power curve"), use_container_width=True)
with st.expander("Theoretical comparison (not system output)"):
    quantity("theoretical")
    st.plotly_chart(plots.xy(v, {"Loyd crosswind bound [kW]": tb["loyd_bound_W"] / 1000}, "Wind speed [m s⁻¹]", "Power [kW]",
                             "Idealised Loyd bound for the same wing (no losses, no retraction)"), use_container_width=True)
st.dataframe(pd.DataFrame({"wind_ms": v, "P_cycle_kW": r["P_cycle_W"] / 1000, "v_out_ms": r["v_o"], "v_in_ms": r["v_i"],
                           "F_out_N": r["F_o"], "F_in_N": r["F_i"], "t_cycle_s": r["t_cycle_s"], "regime": r["regime"]}).iloc[::4].round(2),
             hide_index=True, use_container_width=True)
st.caption("Regime: 0 not operating · 1 unconstrained · 2 force-limited (depowered) · 3 generator-power-limited")

if not s["profile_files"]:
    st.info("Load atmospheric profiles to compute site energy.")
    st.stop()
st.subheader("Site energy versus altitude")
quantity("operational")
obj = st.selectbox("Optimisation objective", OBJECTIVES)
if st.button("Run site analysis", type="primary"):
    with st.spinner("Building power tables and evaluating time series…"):
        res = run_site_analysis({"lat": s["site"]["lat"], "lon": s["site"]["lon"], "profile_files": s["profile_files"],
                                 "awe_config_id": c.id, "objective": obj})
    s["energy"] = res
res = s["energy"]
if res and "energy" in res and "altitude_table" in res["energy"]:
    e = res["energy"]
    t = e["altitude_table"]
    st.caption(f"Experiment ID: `{res['experiment_id']}`")
    opt = e["optimum"]
    if opt:
        band = opt.get("indistinguishable_band_m")
        st.metric("Estimated best altitude (objective: " + obj + ")", f"{opt['altitude_m']:.0f} m",
                  help="Within the discrete height grid; band = altitudes within one interannual standard error")
        if band:
            st.caption(f"Altitudes statistically indistinguishable from the optimum (within 1 SE of interannual mean): {band[0]:.0f}–{band[1]:.0f} m")
    st.plotly_chart(plots.bars(t["altitude_m"].astype(str), t["mean_annual_energy_kWh"] / 1000, "Mean kite altitude [m]",
                               "Mean annual net energy [MWh]", "Altitude vs modelled annual energy (± interannual SD)",
                               err=(t["interannual_sd_kWh"] / 1000).fillna(0)), use_container_width=True)
    st.dataframe(t.round(3), hide_index=True, use_container_width=True)
    st.caption(e.get("caveat", ""))
    if e["excluded_altitudes"]:
        st.caption(f"Excluded (outside configuration limits or data range): {e['excluded_altitudes']}")
    det = st.selectbox("Details for altitude [m]", t["altitude_m"].tolist(), index=int(t["altitude_m"].tolist().index(opt["altitude_m"])) if opt else 0)
    fh = res["fixed_heights"]
    sp = fh[fh.height_agl_m == det].set_index("time_utc")
    pp = CycleParams.from_config(c, operating_altitude_m=det)
    ts = energy_timeseries(sp["wind_speed_ms"], sp["air_density_kgm3"] if sp["air_density_kgm3"].notna().any() else 1.225, pp)
    sm = summarise_energy(ts)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Mean net power", f"{sm['mean_power_W'] / 1000:.2f} kW")
    k2.metric("Capacity factor", f"{sm['capacity_factor']:.3f}", help=sm["capacity_factor_definition"])
    k3.metric("Operating hours", f"{sm['hours_by_state']['operating']:,.0f} h")
    k4.metric("Cut-out hours", f"{sm['hours_by_state']['above_cut_out']:,.0f} h")
    st.dataframe(sm["annual"].round(3), hide_index=True, use_container_width=True)
    st.caption("Years with coverage < 1 are not gap-filled; 'coverage-normalised' is a separate labelled quantity.")
    m1, m2 = st.columns(2)
    m1.plotly_chart(plots.bars(sm["monthly"].index, sm["monthly"]["mean_daily_energy_kWh"], "Month", "Mean daily energy [kWh d⁻¹]",
                               "Monthly modelled energy"), use_container_width=True)
    m2.plotly_chart(plots.bars(sm["seasonal"].index, sm["seasonal"]["mean"] / 1000, "Season (IMD)", "Mean net power [kW]",
                               "Seasonal modelled power"), use_container_width=True)
    st.json(sm["hours_by_state"])
    ok = ts["wind_speed_ms"].notna().to_numpy()
    lb = loss_breakdown(pp, ts["wind_speed_ms"].to_numpy()[ok], ts["air_density_kgm3"].to_numpy()[ok])
    if not lb.empty:
        st.plotly_chart(plots.bars(lb["component"], lb["share_of_reel_out"], "", "Share of reel-out mechanical energy [–]",
                                   "Energy flow (operating samples)"), use_container_width=True)
caveat("Annual energy = Σ P_cycle(t)·Δt over valid time steps (never peak power × hours). Simplified massless quasi-steady "
       "model: gravity, inertia, transitions and launch/landing are neglected.")
