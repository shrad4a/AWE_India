#!/usr/bin/env python
"""Command-line entry points (no UI needed).

  python scripts/awe_cli.py sources                         # source availability panel
  python scripts/awe_cli.py igra-stations                   # fetch NOAA IGRA station list, list Indian stations
  python scripts/awe_cli.py igra-station INM00042182        # download + audit one station
  python scripts/awe_cli.py cds-pilot --lat 22.25 --lon 69.0 --start 2020-01-01 --end 2020-01-07   # recommended for sites
  python scripts/awe_cli.py fetch-l137                                                              # ECMWF level table
  python scripts/awe_cli.py cds-ml-pilot --lat 22.25 --lon 69.0 --start 2020-01-01 --end 2020-01-02 # ERA5 model levels
  python scripts/awe_cli.py era5-pilot --lat 22.25 --lon 69.0 --start 2020-01-01 --end 2020-01-07 [--route model_levels]
  python scripts/awe_cli.py merra2-pilot --lat 22.25 --lon 69.0 --start 2020-01-01 --end 2020-01-03
  python scripts/awe_cli.py l137-check data/reference/era5_l137_ab.csv
  python scripts/awe_cli.py analyse --lat 22.25 --lon 69.0 --files data/processed/.../profiles_*.parquet --config demo-assumed-25m2
  python scripts/awe_cli.py rerun <experiment_id>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("sources")
    sp.add_parser("igra-stations")
    s = sp.add_parser("igra-station"); s.add_argument("station_id"); s.add_argument("--period", default="por")
    sp.add_parser("fetch-l137")
    sp.add_parser("niwe-info")
    s = sp.add_parser("era5-pinn"); s.add_argument("--years", nargs="+", default=["2024"])
    s.add_argument("--profiles", type=int, default=60000); s.add_argument("--epochs", type=int, default=30)
    s.add_argument("--seeds", type=int, default=3)
    s = sp.add_parser("igra-india"); s.add_argument("--min-last-year", type=int, default=2023)
    s = sp.add_parser("pinn-train"); s.add_argument("--epochs", type=int, default=3000); s.add_argument("--folds", type=int, default=5)
    s = sp.add_parser("atlas"); s.add_argument("--config", default="demo-assumed-25m2")
    s.add_argument("--heights", nargs="+", type=float, default=[150, 200, 250, 300, 400, 500])
    s.add_argument("--profile", default="pinn", choices=["pinn", "powerlaw", "none"])
    for name in ("era5-pilot", "cds-pilot", "cds-ml-pilot", "merra2-pilot"):
        s = sp.add_parser(name)
        s.add_argument("--lat", type=float, required=True); s.add_argument("--lon", type=float, required=True)
        s.add_argument("--start", required=True); s.add_argument("--end", required=True)
        if name == "era5-pilot":
            s.add_argument("--route", default="pressure_levels", choices=["pressure_levels", "model_levels"])
    s = sp.add_parser("l137-check"); s.add_argument("path")
    s = sp.add_parser("analyse")
    s.add_argument("--lat", type=float, required=True); s.add_argument("--lon", type=float, required=True)
    s.add_argument("--files", nargs="+", required=True); s.add_argument("--config", default=None)
    s.add_argument("--objective", default="annual_energy")
    s = sp.add_parser("rerun"); s.add_argument("experiment_id")
    a = ap.parse_args(argv)

    if a.cmd == "sources":
        from awe_atlas.data_acquisition.acquisition_manager import assess_sources
        print(pd.DataFrame(assess_sources(probe_network=True))[["key", "status", "detail"]].to_string(index=False))
    elif a.cmd == "igra-stations":
        from awe_atlas.data_acquisition import igra
        st, path = igra.fetch_station_list(force=True)
        ind = igra.indian_stations(st)
        print(f"station list: {path}  ({len(st)} stations, {len(ind)} with country code IN)")
        print(ind[["station_id", "name", "lat", "lon", "elevation_m", "first_year", "last_year", "n_obs"]].to_string(index=False))
    elif a.cmd == "igra-station":
        from awe_atlas.data_acquisition import igra
        st, _ = igra.fetch_station_list()
        row = st[st.station_id == a.station_id].iloc[0]
        df, path = igra.fetch_station_data(a.station_id, a.period)
        d = igra.add_derived(df, float(row["elevation_m"]))
        print(path)
        print(json.dumps(igra.audit(d, "2015-01-01", "2024-12-31"), indent=1, default=str))
    elif a.cmd == "era5-pilot":
        from awe_atlas.atmospheric import vertical_reconstruction as vr
        from awe_atlas.data_acquisition import era5
        from awe_atlas.pipeline import store_profiles
        from awe_atlas.utils.configuration import data_dir
        files = era5.download_arco_pilot(a.lat, a.lon, a.start, f"{a.end} 23:00", route=a.route,
                                         progress=lambda f, m: print(f"{f:5.0%} {m}"))
        if a.route == "pressure_levels":
            dfs = [era5.process_pressure_level_file(f, a.lat, a.lon)[0] for f in files]
        else:
            c = vr.load_l137_coefficients(data_dir() / "reference" / "era5_l137_ab.csv")
            dfs = [era5.process_model_level_file(f, a.lat, a.lon, c)[0] for f in files]
        p = store_profiles(pd.concat(dfs), "ERA5", a.lat, a.lon, [str(f) for f in files], [f"ARCO {a.route}"])
        print(f"harmonised profiles: {p}")
    elif a.cmd == "cds-pilot":
        from awe_atlas.data_acquisition import era5
        from awe_atlas.pipeline import store_profiles
        files = era5.download_cds_pilot(a.lat, a.lon, a.start, a.end, progress=lambda f, m: print(f"{f:5.0%} {m}"))
        dfs = []
        for f in files:
            df, _, meta = era5.process_pressure_level_file(f, a.lat, a.lon)
            print(f"{f.name}: grid {meta['grid_lat']:.2f},{meta['grid_lon']:.2f}; below-ground levels {meta['n_below_ground']}; "
                  f"missing optional {meta['missing_optional']}")
            dfs.append(df)
        p = store_profiles(pd.concat(dfs), "ERA5", a.lat, a.lon, [str(f) for f in files], ["CDS PL+SL", "nearest grid column"])
        print(f"harmonised profiles: {p}")
    elif a.cmd == "era5-pinn":
        from awe_atlas.era5pinn import train
        from awe_atlas.era5pinn.model import Config
        r = train.run(a.years, n_profiles=a.profiles, cfg=Config(epochs=a.epochs), seeds=tuple(range(a.seeds)))
        res = r["results"]
        print(res.round(3).to_string(index=False))
        print("data:", r["summary"]["data_stats"])
        print("stability power-law exponents:", r["summary"]["stability_power_law_alphas"])
        print("best in AWE band (150-500 m):", r["summary"]["best_model_AWE_band"])
        print("physics gain vs ablation (m/s RMSE, mean over seeds):", round(r["summary"]["physics_vs_ablation_ms"], 4),
              "| PINN better in seeds:", r["summary"]["physics_better_in_seeds"])
        print("saved to outputs/era5_pinn/  experiment", r["summary"]["experiment_id"])
    elif a.cmd == "niwe-info":
        from awe_atlas.niwe import reader
        files = reader.find_files()
        if not files:
            print(f"No NIWE file yet. Put it in: {reader.niwe_dir()}")
            return
        print("file:", files[0])
        print("columns detected:", reader.detect_columns(reader.peek(files[0]).columns))
        s_ = reader.summary(files[0])
        print(f"rows: {s_['rows']:,}")
        for k, v in s_["ranges"].items():
            print(f"  {k:10s} min {v['min']:10.3f}  max {v['max']:10.3f}  mean {v['mean']:10.3f}")
    elif a.cmd == "igra-india":
        from awe_atlas.ml import profile_dataset as pdset
        print(pdset.download_all(a.min_last_year, progress=lambda f, m: print(f"{f:5.0%} {m}")).to_string(index=False))
        tab, aud = pdset.build_training_table(a.min_last_year)
        print(aud.to_string(index=False))
        print(f"training rows: {len(tab)} from {tab['station_id'].nunique() if len(tab) else 0} stations -> outputs/pinn/")
    elif a.cmd == "pinn-train":
        from awe_atlas.ml import pinn_profile as pp
        from awe_atlas.ml.profile_dataset import load_training_table
        tab = load_training_table()
        if tab is None or tab.empty:
            print("No IGRA training table. Run: igra-india"); return
        res = pp.train_and_save(tab, pp.PINNConfig(epochs=a.epochs), a.folds)
        print(res["summary"].round(4).to_string())
        print("physics helps in folds:", res["summary"].attrs["physics_helps_in_folds"])
        print("model saved:", res["path"])
    elif a.cmd == "atlas":
        from awe_atlas.niwe.atlas import PowerLawProfile, compute_atlas
        prof = None
        if a.profile == "pinn":
            from awe_atlas.ml.pinn_profile import PINNProfile
            prof = PINNProfile.load()
        elif a.profile == "powerlaw":
            prof = PowerLawProfile()
        heights = a.heights if prof is not None else [150]
        r = compute_atlas(a.config, heights, prof, progress=lambda i, n: print(f"chunk {i + 1}: {n:,} points"))
        print(f"atlas {r['experiment_id']} -> {r['dir']}")
        print(r["top"].head(20)[["lat", "lon", "speed150", "best_height_m", "E_best_kWh", "capacity_factor"]].round(3).to_string(index=False))
    elif a.cmd == "fetch-l137":
        from awe_atlas.data_acquisition.era5 import fetch_l137_table
        from awe_atlas.atmospheric.vertical_reconstruction import load_l137_coefficients
        p = fetch_l137_table()
        print(f"saved and validated {p}: " + "; ".join(load_l137_coefficients(p).notes))
    elif a.cmd == "cds-ml-pilot":
        from awe_atlas.atmospheric import vertical_reconstruction as vr
        from awe_atlas.data_acquisition import era5
        from awe_atlas.pipeline import store_profiles
        from awe_atlas.utils.configuration import data_dir
        coeffs = vr.load_l137_coefficients(data_dir() / "reference" / "era5_l137_ab.csv")  # fail BEFORE downloading
        files = era5.download_cds_model_level_pilot(a.lat, a.lon, a.start, a.end, progress=lambda f, m: print(f"{f:5.0%} {m}"))
        dfs = []
        for f in files:
            df, meta = era5.process_model_level_file(f, a.lat, a.lon, coeffs)
            chk = meta["vertical_check"]
            print(f"{f.name}: grid {meta['grid_lat']:.2f},{meta['grid_lon']:.2f}; heights ok={chk['ok']} {chk['messages']}")
            dfs.append(df)
        p = store_profiles(pd.concat(dfs), "ERA5", a.lat, a.lon, [str(f) for f in files], ["CDS/MARS model levels", "hydrostatic heights"])
        lo = pd.concat(dfs)
        print(lo[lo.time_utc == lo.time_utc.min()][["level", "height_agl_m", "pressure_pa", "wind_speed_ms"]].tail(12).round(1).to_string(index=False))
        print(f"harmonised profiles: {p}")
    elif a.cmd == "merra2-pilot":
        from awe_atlas.data_acquisition import merra2
        from awe_atlas.pipeline import store_profiles
        files = merra2.download_pilot(a.lat, a.lon, a.start, a.end)
        df = pd.concat([merra2.process_file(f, a.lat, a.lon)[0] for f in files])
        print(store_profiles(df, "MERRA-2", a.lat, a.lon, [str(f) for f in files], ["OPeNDAP subset"]))
    elif a.cmd == "l137-check":
        from awe_atlas.atmospheric.vertical_reconstruction import load_l137_coefficients
        c = load_l137_coefficients(a.path)
        print(f"OK: {c.nlev} levels; " + "; ".join(c.notes))
    elif a.cmd == "analyse":
        from awe_atlas.pipeline import run_site_analysis
        r = run_site_analysis({"lat": a.lat, "lon": a.lon, "profile_files": a.files, "awe_config_id": a.config, "objective": a.objective})
        print(f"experiment {r['experiment_id']}")
        print(r["profile_summary"].round(2).to_string())
        if "energy" in r and "altitude_table" in r["energy"]:
            print(r["energy"]["altitude_table"].round(1).to_string(index=False))
            print("optimum:", r["energy"]["optimum"])
    elif a.cmd == "rerun":
        from awe_atlas.pipeline import rerun
        r = rerun(a.experiment_id)
        print(f"reproduced experiment {r['experiment_id']}")


if __name__ == "__main__":
    main()
