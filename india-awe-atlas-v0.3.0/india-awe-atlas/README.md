# India AWE Atlas

**Atmospheric resource assessment, AWE energy modelling and site-feasibility platform for India** — v0.1.0
(NIWE-based national AWE atlas with an IGRA-trained PINN wind-profile model).

The scientific engine (`src/awe_atlas`) is independent of the Streamlit UI (`app/`). Every result is linked to
provenance records and an experiment ID, and can be re-run from its stored configuration.

> This software does not guarantee publishable results, does not provide aviation clearance or grid-capacity
> assessments, and its AWE energy figures are **modelled** (simplified quasi-steady pumping cycle), not measured.

## v0.2: what the app does
**Question:** where in India is airborne wind energy (AWE) worth deploying?
* **Main dataset:** NIWE *India Wind Potential 150 m atlas* (500 m grid; mean speed, Weibull k/A, density, …).
* **Secondary dataset:** NOAA IGRA v2.2 radiosondes at Indian stations, used to **train and test** the PINN.
* **PINN:** learns U(z)/U(150 m) (how wind changes with height) with physics constraints; tested on held-out stations
  against power-law baselines and a no-physics ablation.
* **Energy:** pumping-kite cycle model x NIWE Weibull distribution (scaled to each kite height by the PINN) →
  modelled annual energy, best height and capacity factor for every NIWE grid point → India map + top-sites list.

## v0.3: ERA5 PINN (experiment E2)
Put ERA5 files in `data\raw\era5\<year>\era5_pl_<year>.nc` + `era5_sl_<year>.nc`, then double-click
**`windows\train-era5-pinn.bat`**. It trains on every complete year and tests on held-out regions *and* days
against the 1/7 power law, a stability-class power law and a no-physics network. Results: page **ERA5 PINN** and
`outputs\era5_pinn\`. New kite configurations: E4 (TU Delft, published), Falcon 100 kW, SkySails PN-14.

## Windows: double-click (easiest), in the `windows` folder
1. **`setup.bat`**: one-time install.
2. Copy the NIWE file (`150m_Map_Data_A_to_G.zip` or the CSV) into **`data\raw\niwe\`**.
3. **`get-data.bat`**: downloads IGRA for all active Indian stations and builds the PINN training table.
4. **`run-model.bat`**: checks the NIWE file, trains + cross-validates the PINN, computes the India map.
5. **`start.bat`**: opens the app → page **AWE Site Map**.
6. **`update.bat`**: installs a newer zip from Downloads (keeps your data).

## Quick start
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m pytest -q                      # unit + integration + UI smoke tests
streamlit run app/Home.py                # → http://localhost:8501
```
Docker: `cp .env.example .env && docker compose up --build atlas` (see `docs/deployment.md`).

### First real-data run (recommended order)
```bash
python scripts/awe_cli.py sources                                    # what is reachable / needs credentials
python scripts/awe_cli.py igra-stations                              # NOAA IGRA v2.2 inventory, Indian stations
python scripts/awe_cli.py era5-pilot --lat 22.25 --lon 69.0 --start 2020-01-01 --end 2020-01-07
python scripts/awe_cli.py igra-station <INM… id near your site>      # one station + availability audit
python scripts/awe_cli.py analyse --lat 22.25 --lon 69.0 --files data/processed/profiles/era5/<site>/profiles_*.parquet --config demo-assumed-25m2
python scripts/awe_cli.py rerun <experiment_id>                      # reproducibility check
```
Credentials (CDS, NASA Earthdata) and the ECMWF L137 coefficient table: `docs/data_sources.md`.

## What is implemented
| Area | Module(s) | Status |
|---|---|---|
| Config, logging, provenance, immutable raw store, manifest, SQLite experiment registry | `utils/` | done, tested |
| ERA5: ARCO-ERA5 pressure-level & model-level pilot (chunked, resumable), CDS request builders, upload | `data_acquisition/era5.py` | implemented; **not executed against the live store here** |
| L137 hybrid → pressure → geopotential → geometric AGL; pressure-level heights with below-ground masking | `atmospheric/vertical_reconstruction.py` | done, tested (synthetic coefficients) |
| MERRA-2 M2I3NVASM via Earthdata/OPeNDAP, harmonisation | `data_acquisition/merra2.py` | implemented; **OPeNDAP path unverified** |
| IGRA v2.2 inventory, Indian stations, station files, parser, QC flags, audit | `data_acquisition/igra.py` | done, parser tested on format-conformant synthetic text |
| Wind, direction convention, density, interpolation (no extrapolation), statistics, shear/veer, QC | `atmospheric/` | done, tested |
| Matching, metrics, circular statistics, block-bootstrap CIs, stratified reports | `validation/` | done, tested |
| AWE configuration DB (traceable parameters), aerodynamics, quasi-steady pumping cycle, energy, altitude scan | `awe/` | done, tested |
| Monte Carlo, P90/P50/P10, sensitivity, ranking stability | `uncertainty/` | done, tested |
| GIS: DEM (DSM), WorldCover, WDPA, airspace (manual layers + metadata), grid distance, 3-tier screening, feasibility status, transparent composite score | `gis/` | done; raster paths need rasterio (untested here) |
| Experimental kite import/mapping, baro altitude, QC, flight comparison | `experimental/` | done, tested |
| ML baselines with blocked CV; PINN specification + scaffold; ablation test | `ml/` | baselines implemented; PINN untrained/untested |
| Reports: JSON, Markdown, PDF, CSV | `reporting/` | done |
| Streamlit UI, 10 pages | `app/` | all pages smoke-tested with stub UI modules |
| AWEbox | `awe/awebox_integration.py` | **not integrated** (status detection only) |

## Reference AWE configurations
* `tud-v3-25m2-partial` — published values from van der Vlugt et al. (2019) Table 1; unknowns left null, so the energy
  model refuses to run on it until completed from the paper.
* `demo-assumed-25m2` — same geometry with **analyst-assumed** aerodynamics/operations, for software demonstration only.

## Documentation
`docs/methodology.md` · `docs/data_sources.md` · `docs/data_dictionary.md` · `docs/scientific_assumptions.md` ·
`docs/validation_protocol.md` · `docs/deployment.md`

## Build-environment report (this delivery)
* Environment: Python 3.13, no package installs and no outbound access to NOAA/GCS/NASA/Copernicus. Streamlit, Plotly,
  Folium, xarray, zarr, gcsfs, geopandas, rasterio, pyarrow and torch were unavailable.
* Tests: `python -m pytest -q` → 53 passed (52 engine/integration + 1 UI smoke test that runs all 11 pages against stub
  `streamlit`/`plotly`/`folium` modules). Parquet falls back to CSV.gz when pyarrow is absent.
* **Real data sources accessed: none.** Store paths and URLs were checked against provider documentation, not downloaded.
  The first run on a networked machine should do the pilot commands above and confirm the ARCO variable names, the
  MERRA-2 OPeNDAP subset and the IGRA column positions.
