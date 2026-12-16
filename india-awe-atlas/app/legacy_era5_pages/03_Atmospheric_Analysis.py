from components.common import caveat, page, quantity, state
from components import plots

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from awe_atlas.atmospheric import shear, veer
from awe_atlas.atmospheric import wind_profiles as wp
from awe_atlas.atmospheric.quality_control import qc_profiles
from awe_atlas.pipeline import load_profiles
from awe_atlas.utils.configuration import load_default_config
from awe_atlas.validation.circular_statistics import circular_mean

page("Atmospheric Analysis")
s = state()
cfg = load_default_config()
if not s["profile_files"]:
    st.info("Load or acquire atmospheric profiles in the Site Explorer first.")
    st.stop()

heights = st.multiselect("Analysis heights AGL [m]", cfg["atmosphere"]["analysis_heights_agl_m"] + [2500, 3000],
                         default=cfg["atmosphere"]["analysis_heights_agl_m"])


@st.cache_data(show_spinner="Interpolating profiles to fixed heights…")
def prepare(files: tuple, heights: tuple):
    prof = load_profiles([Path(f) for f in files])
    prof, rep = qc_profiles(prof)
    fh = wp.profiles_to_heights(prof[prof["qc_flag"] == 0], list(heights))
    return prof, fh, rep.to_dict()


prof, fh, qcrep = prepare(tuple(s["profile_files"]), tuple(sorted(heights)))
sources = sorted(fh["source"].unique())
src = st.selectbox("Dataset", sources)
d = fh[fh["source"] == src]
spd, wdir = wp.to_wide(d, "wind_speed_ms"), wp.to_wide(d, "wind_direction_deg")
s["analysis"] = {"source": src, "summary": wp.profile_summary(spd), "qc": qcrep, "n_times": int(len(spd)),
                 "period": [str(spd.index.min()), str(spd.index.max())]}

quantity("resource")
c1, c2, c3 = st.columns(3)
c1.metric("Time steps", f"{len(spd):,}")
c2.metric("Period (UTC)", f"{spd.index.min():%Y-%m-%d} → {spd.index.max():%Y-%m-%d}")
c3.metric("QC-flagged rows", f"{sum(v for k, v in qcrep['issues'].items() if isinstance(v, int) and not k.startswith('error')):,}")
empty = [h for h in spd.columns if spd[h].notna().sum() == 0]
if empty:
    st.warning(f"No data (outside the source's vertical range — not extrapolated) at: {empty} m")

summ = wp.profile_summary(spd)
a, b = st.columns(2)
a.plotly_chart(plots.profile_band(summ.dropna(), f"{src}: wind speed vs height"), use_container_width=True)
dir_mean = pd.Series({h: circular_mean(wdir[h]) for h in wdir.columns})
b.plotly_chart(plots.xy(dir_mean.to_numpy(), {"circular mean direction": dir_mean.index.to_numpy()}, "Wind direction (from) [°]",
                        "Height above ground [m]", "Mean wind direction vs height (circular mean)"), use_container_width=True)
st.dataframe(summ.round(3), use_container_width=True)

st.subheader("Seasonal, monthly and diurnal variation")
seas, seas_n = wp.grouped_profiles(spd, "season")
st.plotly_chart(plots.lines_vs_height(seas, "Wind speed [m s⁻¹]", "Seasonal mean profiles (IMD seasons)"), use_container_width=True)
st.caption(f"Samples per season: {seas_n.iloc[:, 0].to_dict()}")
mon, _ = wp.grouped_profiles(spd, "month")
hr, _ = wp.grouped_profiles(spd, "hour_local", tz_offset_hours=5.5)
x1, x2 = st.columns(2)
x1.plotly_chart(plots.heatmap(mon.T, "Month", "Height AGL [m]", "m s⁻¹", "Monthly mean wind speed"), use_container_width=True)
x2.plotly_chart(plots.heatmap(hr.T, "Hour (IST, UTC+5:30)", "Height AGL [m]", "m s⁻¹", "Diurnal mean wind speed"), use_container_width=True)
dt_h = pd.Series(spd.index).diff().median() / pd.Timedelta(hours=1)
if dt_h > 1:
    st.caption(f"Sampling interval {dt_h:.0f} h: diurnal cycle resolved only at {int(24 / dt_h)} hours per day.")

st.subheader("Distributions at one height")
hsel = st.selectbox("Height [m]", [h for h in spd.columns if h not in empty])
x = spd[hsel]
w = wp.weibull_fit(x)
e1, e2 = st.columns(2)
e1.plotly_chart(plots.histogram(x.dropna(), "Wind speed [m s⁻¹]", f"Distribution at {hsel:.0f} m (Weibull k={w['k']:.2f}, c={w['c']:.2f} m s⁻¹, KS={w['ks_stat']:.3f})"), use_container_width=True)
ex = wp.exceedance_curve(x)
e2.plotly_chart(plots.xy(ex["threshold_ms"], {"exceedance": ex["exceedance_fraction"] * 100}, "Threshold [m s⁻¹]", "Time exceeded [%]",
                         f"Exceedance at {hsel:.0f} m"), use_container_width=True)
rose = wp.wind_rose(x, wdir[hsel])
r1, r2 = st.columns(2)
r1.plotly_chart(plots.wind_rose(rose, f"Wind rose at {hsel:.0f} m (frequency %)"), use_container_width=True)
calm = st.number_input("Calm threshold [m s⁻¹]", value=3.0)
high = st.number_input("High-wind threshold [m s⁻¹]", value=20.0)
r2.json(wp.calm_high_fractions(x, calm, high))
runs = wp.persistence(x, calm, above=True)
r2.caption(f"Persistence ≥ {calm} m s⁻¹: median run {runs.median():.1f} h, max {runs.max():.0f} h (gaps break runs)" if len(runs) else "No runs")

st.subheader("Shear and veer")
valid_h = [h for h in spd.columns if h not in empty]
fits = shear.compare_shear_models(np.array(valid_h, float), summ.loc[valid_h, "mean"].to_numpy())
st.json(fits)
st.caption("Fits to the MEAN profile. Power-law and log-law parameters are curve-fit descriptors; no universal exponent is assumed.")
if len(valid_h) >= 2:
    h1, h2 = st.select_slider("Layer for time-resolved shear/veer [m]", valid_h, value=(valid_h[0], valid_h[min(3, len(valid_h) - 1)]))
    if h1 != h2:
        alpha = shear.power_law_exponent(spd[h1], spd[h2], h1, h2)
        vr_ = veer.veer_from_uv(*(wp.to_wide(d, "u_ms")[h1], wp.to_wide(d, "v_ms")[h1], wp.to_wide(d, "u_ms")[h2], wp.to_wide(d, "v_ms")[h2]))
        sa = pd.Series(alpha, index=spd.index).groupby(spd.index.hour).median()
        sv = pd.Series(vr_, index=spd.index).groupby(spd.index.hour).median()
        st.plotly_chart(plots.xy(sa.index, {"median α": sa.values}, "Hour [UTC]", "Power-law exponent α [–]",
                                 f"Layer {h1:.0f}–{h2:.0f} m exponent by hour"), use_container_width=True)
        st.plotly_chart(plots.xy(sv.index, {"median veer": sv.values}, "Hour [UTC]", "Veer [°] (+ clockwise with height)",
                                 f"Veer {h1:.0f}→{h2:.0f} m by hour"), use_container_width=True)

st.subheader("Temporal variability (not turbulence)")
tv = wp.temporal_variability(x, "1D")
st.plotly_chart(plots.xy(tv.index, {"daily CV": tv["cv"]}, "Date", "Std / mean of samples in day [–]", "Day-scale variability"), use_container_width=True)
res, msg = wp.turbulence_intensity(x)
st.caption(f"Turbulence intensity: {msg}")

if len(sources) > 1:
    st.subheader("Dataset comparison (inter-reanalysis, not validation)")
    comp = fh.groupby(["source", "height_agl_m"])["wind_speed_ms"].mean().unstack(0)
    st.plotly_chart(plots.lines_vs_height(comp.T, "Mean wind speed [m s⁻¹]", "Mean profiles by dataset (own sampling times)"),
                    use_container_width=True)
caveat("Reanalysis profiles are model estimates for a grid cell. Heights outside each source's vertical range are left empty.")
