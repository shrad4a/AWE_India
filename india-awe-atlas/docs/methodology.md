# Methodology (v0.2)

## 0. v0.2 national atlas pipeline  [`niwe/`, `ml/profile_dataset.py`, `ml/pinn_profile.py`]
1. **NIWE 150 m atlas (main dataset).** Per 500 m grid point: Weibull k, A at 150 m, mean density, pressure.
   Ground elevation estimated from 150 m pressure with the ISA formula z = 44330.8 (1 − (p/101.325)^0.190263) − 150 m.
2. **IGRA training data (secondary).** Per sounding, u and v interpolated in ln z to 50–1000 m (surface wind at 10 m;
   only between observed levels ≤ 400 m apart; no extrapolation). Per station: r(z) = mean U(z) / mean U(150 m) over
   soundings with both heights; stations need ≥ 100 such soundings per height.
3. **PINN.** r = (z/150)^α(x), α = softplus(MLP(lat, lon, elevation, ln(z/150))). Hard constraints: r(150) = 1, r > 0,
   r → 0 at the ground. Soft physics: neutral surface-layer similarity (∂²U/∂(ln z)² = 0 for 20–100 m) and α ≤ 0.6.
   NumPy implementation with analytic gradients (verified against finite differences) and Adam.
4. **Evaluation.** Leave-stations-out cross-validation vs the 1/7 power law, a fitted global power law, and the same
   network without physics (ablation). The map may use whichever model is best on held-out stations.
5. **Energy per grid point.** A(h) = A₁₅₀ · r(h) with k unchanged (assumption), ρ(h) = ρ₁₅₀ e^{−(h−150)/8500};
   E(h) = 8766 h · Σ_i P_cycle(v_i, ρ_h) · F_i(k, A_h) over 0.5 m/s bins; best height = argmax E(h).
6. **Limits.** NIWE is a modelled climatology (no seasons or hours). IGRA samples ~05:30 and ~17:30 IST only. The
   k-invariance with height is an assumption. Energy uses the configured kite parameters (demo values are assumed).

# Methodology of the single-site ERA5 pathway (v0.1, retained)

All equations below are implemented in `src/awe_atlas`; the module is named in brackets.

## 1. Vertical coordinates  [`atmospheric/vertical_reconstruction.py`]

**ERA5 model levels (L137).** Half-level pressure `p_{k+1/2} = a_{k+1/2} + b_{k+1/2} p_s`, k+1/2 = 0 (top) … 137 (surface);
full-level pressure is the arithmetic mean of the bounding half levels. Geopotential on full levels is integrated
upward from the surface geopotential with the IFS discretisation used in ECMWF's public `compute_geopotential_on_ml.py`
(R_d = 287.06 J kg⁻¹ K⁻¹, T_v = T(1 + 0.609133 q); top level uses α = ln 2 and p_{1/2} → 0.1 Pa). The integration needs a
contiguous block of levels ending at level 137. Coefficients are **not** embedded in the code; they are loaded from the
ECMWF L137 table or the GRIB `pv` key and validated (138 half levels, a₀ = b₀ = 0, b_N = 1, a_N = 0, strictly increasing
half-level pressure for p_s ∈ {500, 1013.25, 1050} hPa).

**ERA5 pressure levels.** Heights from the archived geopotential `z`; levels with p > p_s or z ≤ z_s are below the model
surface and masked (NaN, QC flag 4). Vertical resolution near the surface is coarse (~25 hPa ≈ 200–250 m).

**MERRA-2.** `H` (mid-layer height above sea level) × g₀ is treated as geopotential; AGL = z(H g₀) − z(PHIS). lev = 1 is the top.

**Heights.** Geopotential height H = Φ/g₀ (g₀ = 9.80665); geometric height z = R_E H/(R_E − H) with R_E = 6 371 229 m; AGL =
z(Φ) − z(Φ_s). Both the original vertical coordinate (level number) and the reconstructed AGL height are stored.
Checks: monotonicity, lowest-level plausibility, count of NaN/below-ground levels.

## 2. Wind and interpolation  [`atmospheric/wind_calculations.py`, `wind_profiles.py`]
Speed √(u² + v²). Direction is meteorological (from, clockwise from north): `(atan2(−u, −v) in degrees) mod 360`; calm → NaN.
Fixed-height values: u and v interpolated linearly in ln z, speed/direction recomputed from the interpolated components.
Targets outside a profile's range are NaN; extrapolation exists only as an explicit, flagged option.

## 3. Resource statistics
Per height: n, missing, mean, SD, empirical P10/P50/P90; seasonal (IMD: JF, MAM, JJAS, OND), monthly, diurnal (UTC and IST)
means with counts; 2-parameter Weibull (MLE, location 0) with KS statistic; exceedance curves; persistence (runs broken at
time gaps); calm/high-wind fractions; wind roses (16 sectors centred on north). Shear: finite differences, layer power-law
exponent per time step, and least-squares power-law and log-law fits with R²/RMSE side by side. Veer: wrapped directional
difference computed from vector components. Temporal variability (CV within windows) is distinguished from turbulence
intensity, which is refused unless the sampling interval is ≤ 1 s.

## 4. Validation  [`validation/`]
Nearest model time within ±30 min of the radiosonde release time (nominal hour when release time is missing); model u, v
interpolated (ln z) to observed heights; observed heights outside the model column are excluded and counted. Metrics: MBE,
MAE, RMSE, SD of error, Pearson r, r²; direction errors wrapped to [−180°, 180°) with circular bias, MAE, RMSE and circular SD.
95 % CIs by moving-block bootstrap over days (default 10-day blocks, 1000 resamples) to respect serial and within-sounding
dependence. Stratified by height bin, IMD season, month and hour; bins with n < 30 flagged. Sample counts accompany every metric.
ERA5–MERRA-2 differences are labelled *inter-reanalysis comparison*, never validation.

## 5. AWE cycle model  [`awe/pumping_cycle.py`]
Massless, straight-tether, quasi-steady model at azimuth 0 (Schmehl, Noom & van der Vlugt 2013):
`F = ½ ρ S C_R (1 + E²)(cos β − f)² v_w²`, `C_R = √(C_L² + C_D,eff²)`, `E = C_L/C_D,eff`, `f = v_reel/v_w`,
tether drag lumped as `C_D,eff = C_D + C_D,t d L/(4S)`. Reel-out (powered, f > 0) and reel-in (depowered, f < 0) cover the
same stroke ΔL. `E_net = η_g F_o ΔL − F_i ΔL/η_m`, `P_cycle = E_net/(ΔL/v_o + ΔL/v_i)`. Constraints: F_o held at F_max by
depowering; infeasible if F_i > F_max, v_o > v_o,max, v_i > v_i,max, or η_g F_o v_o > P_rated. Reeling speeds maximise
P_cycle by 60 × 60 grid search. Operating window cut-in ≤ v_w ≤ cut-out at the mean kite height.
**Neglected:** gravity, inertia, sag, transition phases, turning, wind variation along the path, launch/landing, control
consumption. Results are *modelled cycle energy*.

## 6. Energy  [`awe/energy.py`, `awe/altitude.py`]
Power table P(ρ, v) (v 0–40 m s⁻¹ step 0.25; ρ 0.80–1.35 step 0.05) with bilinear interpolation; out-of-grid → NaN.
Annual energy = Σ P_cycle(t) Δt over valid steps, per calendar year with coverage fraction; no gap filling. CF = mean
P_cycle over valid steps / rated electrical power. Hours by state: no data, below cut-in, operating, above cut-out,
not net-positive. Altitude scan: the stroke interval is shifted so the mean kite height equals each candidate height within
the configuration's limits and the data range; optimum reported with the interannual SD and the band of heights within one
standard error.

## 7. Uncertainty  [`uncertainty/`]
Monte Carlo over parameters with documented distributions (uniform/range, truncated normal, triangular) plus a
multiplicative wind-speed scale factor (to be set from validation results). Output per sample: long-term mean annual energy.
P90/P50/P10 = 10th/50th/90th percentile of samples (P90 exceeded by 90 %). Sensitivity: Spearman ρ and standardised
regression coefficients with linear-model R². Ranking stability by common random numbers. Interannual variability is kept
separate.

## 8. Screening and feasibility  [`gis/site_screening.py`]
Hard exclusions (verified legal/physical only), conditional constraints, suitability indicators, and explicit
not-assessed layers. Status rules are in the module docstring; lack of data yields *Insufficient data*, never suitability.
Optional composite score: weighted mean of min–max normalised metrics with user weights, Dirichlet weight-sensitivity, and hard
constraints excluded from the score.
