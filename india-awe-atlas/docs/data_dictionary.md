# Data dictionary

## Harmonised profile table (`data/processed/profiles/<source>/<site>/profiles_<UTC stamp>.parquet`)
| column | unit | description |
|---|---|---|
| time_utc | UTC (naive) | valid time |
| lat, lon | degree | requested site coordinates (grid column recorded in provenance/metadata) |
| source | – | ERA5, MERRA-2, SYNTHETIC (tests only) |
| level | – | original vertical index (model level, layer, or pressure level in hPa) |
| vertical_coordinate | – | `hybrid_model_level`, `pressure_level_hPa`, `merra2_model_layer` |
| height_agl_m | m | reconstructed geometric height above ground |
| pressure_pa | Pa | level pressure |
| u_ms, v_ms | m s⁻¹ | eastward / northward wind |
| wind_speed_ms | m s⁻¹ | √(u²+v²) |
| wind_direction_deg | degree | meteorological, from, clockwise from north; NaN when calm |
| temperature_k | K | air temperature |
| specific_humidity_kgkg | kg kg⁻¹ | specific humidity |
| air_density_kgm3 | kg m⁻³ | p/(R_d T_v) |
| qc_flag | bit flags | 0 ok, 1 missing, 2 implausible speed, 4 below ground, 8 duplicate |
| processing | – | short processing description |

## Fixed-height table (`profiles_to_heights`)
time_utc, source, height_agl_m, u_ms, v_ms, wind_speed_ms, wind_direction_deg, air_density_kgm3, extrapolated (bool).

## IGRA parsed table
station_id, nominal_time_utc, release_time_utc, obs_time_utc, sounding_lat/lon, lvltyp1, lvltyp2, pressure_pa, pflag,
gph_m (geopotential height MSL), zflag, temp_c, tflag, rh_pct, dpdp_c, wdir_deg, wspd_ms; derived u_ms, v_ms, height_agl_m, wind_ok.

## Energy time series
wind_speed_ms, air_density_kgm3, wind_power_density_Wm2 (resource), P_cycle_W (modelled), P_operational_W (modelled ×
availability), state (0 no data, 1 below cut-in, 2 operating, 3 above cut-out, 4 not net-positive).

## Provenance record (sidecar `<file>.provenance.json`, manifest `data/manifest.jsonl`)
dataset_name, provider, product_id, version, source_uri, retrieval_timestamp, temporal/spatial/vertical coverage, variables,
units, original_resolution, processing_steps, software_version, quality_control, checksum_sha256, licence, local_path,
acquisition_method, synthetic, notes.

## Experiment registry (`outputs/experiments/registry.sqlite`, `outputs/experiments/<id>/config.json`)
experiment_id = sha256(config hash, code version, input checksums)[:16].
