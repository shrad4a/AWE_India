# Validation protocol

1. **Audit first** (`igra.audit`): soundings per year and per nominal hour, gaps (> 7 d), wind availability below 3 km,
   QC-flag counts. Stations or years with insufficient coverage are reported, not silently used.
2. **Acquire reanalysis at station coordinates** (same site tag) for the audited period.
3. **Match**: release time (else nominal hour) ↔ nearest reanalysis time within ±30 min; model interpolated (ln z) to
   observed heights; no extrapolation; removed (−8888) and missing (−9999) values excluded.
4. **Metrics**: speed MBE/MAE/RMSE/SDE/r/r², u and v separately, circular direction metrics; n and missing beside each.
5. **Dependence**: block-bootstrap CIs over days; stratify by station, height bin, season, month, hour; never pool stations
   without also reporting station-level results.
6. **Inter-reanalysis**: ERA5 vs MERRA-2 at common heights/times (3-hourly) — labelled comparison, not validation.
7. **Use in UQ**: wind-speed scale-factor SD for Monte Carlo should be justified from the station-level bias/RMSE
   at AWE-relevant heights; record the choice in the experiment configuration.
8. **ML**: any bias-correction model must beat the raw reanalysis on blocked (time-grouped) CV; PINNs additionally pass
   the ablation in `ml/ablation.py`.
