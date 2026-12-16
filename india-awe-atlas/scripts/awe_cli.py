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
    s.add_argument("--seeds", type=int, default=3); s.add_argument("--holdout", default=None, help="year used only for testing")
    s = sp.add_parser("learning-curve"); s.add_argument("--years", nargs="+", default=["2024"]); s.add_argument("--holdout", default=None)
    s.add_argument("--epochs", type=int, default=30); s.add_argument("--seeds", type=int, default=3)
    s = sp.add_parser("e3"); s.add_argument("--years", nargs="+", default=["2024"]); s.add_argument("--config", default="e4-tud-20kw-25m2")
    s.add_argument("--stride", type=int, default=2); s.add_argument("--alt-step", type=float, default=50.0)
    s = sp.add_parser("validate", help="bidirectional year hold-out + leave-one-region-out + bootstrap CIs (E2)")
    s.add_argument("--years", nargs="+", default=["2023", "2024"]); s.add_argument("--profiles", type=int, default=60000)
    s.add_argument("--epochs", type=int, default=30); s.add_argument("--seeds", type=int, default=3)
    s.add_argument("--boot", type=int, default=2000); s.add_argument("--buffer-deg", type=float, default=2.0)
    s.add_argument("--no-regional", action="store_true")
    s.add_argument("--holdout", default=None, help="e.g. 2025: train on the other years pooled, test on this one")
    s = sp.add_parser("e3-heldout", help="E3 on a year the networks never saw (needs `validate` first)")
    s.add_argument("--train", required=True); s.add_argument("--test", required=True)
    s.add_argument("--config", default="e4-tud-20kw-25m2"); s.add_argument("--stride", type=int, default=1, help="1 = every 0.25 deg ERA5 cell (default), 2 = every second")
    s.add_argument("--alt-step", type=float, default=50.0); s.add_argument("--boot", type=int, default=500)
    s.add_argument("--no-clip", action="store_true", help="do not restrict the grid to India's outline")
    s = sp.add_parser("india-boundary", help="make data/gis/india_boundary.geojson (Natural Earth, India point of view; downloads once)")
    s = sp.add_parser("e1", help="ERA5 vs the NIWE 150 m atlas (season-weighted, spatial pattern first)")
    s.add_argument("--years", nargs="+", default=["2024"]); s.add_argument("--boot", type=int, default=500)
    s.add_argument("--min-niwe-points", type=int, default=100)
    s = sp.add_parser("dashboard-build", help="prepare the dashboard data (atlas cells, protected areas, kite power tables)")
    s.add_argument("--train", default="all-but-2025"); s.add_argument("--test", default="2025")
    s.add_argument("--config", default="e4-tud-20kw-25m2"); s.add_argument("--wdpa-dir", default=None)
    s.add_argument("--rebuild-gis", action="store_true", help="re-read the WDPA shapefiles (slow); done automatically the first time")
    s = sp.add_parser("dashboard-serve", help="start the dashboard (React page + Python API) and open it in the browser")
    s.add_argument("--port", type=int, default=8501); s.add_argument("--no-browser", action="store_true")
    s = sp.add_parser("dashboard-check", help="run the live-forecast pipeline for one point and print the result (tests the internet part)")
    s.add_argument("--lat", type=float, default=23.0); s.add_argument("--lon", type=float, default=70.0)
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
        r = train.run(a.years, n_profiles=a.profiles, cfg=Config(epochs=a.epochs), seeds=tuple(range(a.seeds)), holdout_year=a.holdout)
        res = r["results"]
        print(res.round(3).to_string(index=False))
        print("data:", r["summary"]["data_stats"])
        print("stability power-law exponents:", r["summary"]["stability_power_law_alphas"])
        print("best in AWE band (150-500 m):", r["summary"]["best_model_AWE_band"])
        print("physics gain vs ablation (m/s RMSE, mean over seeds):", round(r["summary"]["physics_vs_ablation_ms"], 4),
              "| PINN better in seeds:", r["summary"]["physics_better_in_seeds"])
        print("saved to outputs/era5_pinn/  experiment", r["summary"]["experiment_id"])
    elif a.cmd == "learning-curve":
        from awe_atlas.era5pinn import train
        from awe_atlas.era5pinn.model import Config
        df = train.learning_curve(a.years, holdout_year=a.holdout, cfg=Config(epochs=a.epochs), seeds=tuple(range(a.seeds)))
        piv = df[df.subset == "AWE band 150-500 m"].pivot(index="train_fraction", columns="model", values="rmse_ms")
        piv["PINN minus NN"] = piv["ERA5 PINN"] - piv["NN without physics (ablation)"]
        print("\nRMSE in the AWE band (m/s) vs training-set size; negative 'PINN minus NN' = physics helps")
        print(piv.round(3).to_string())
    elif a.cmd == "e3":
        from awe_atlas.e3 import engine
        from awe_atlas.era5pinn import dataset as _ds
        res = engine.run([_ds.load_year(y) for y in a.years], config_id=a.config, stride=a.stride, alt_step=a.alt_step)
        out = engine.save_outputs(res)
        import pandas as _pd
        _pd.set_option("display.width", 200)
        print("\nSame kite model, different atmospheric input (best altitude per cell; reference = ERA5 direct)")
        print(out["comparison"].round(3).to_string(index=False))
        print("\nMean capacity factor by altitude (%):")
        print(out["altitude_table"].round(2).to_string())
        b = out["bootstrap"]
        print(f"\nTop-{int(b['top_fraction']*100)}% sites shared by ALL inputs (Jaccard, bootstrap over {b['n_days']} days): "
              f"{b['jaccard_all_inputs_mean']:.2f} +/- {b['jaccard_all_inputs_sd']:.2f}")
        print(f"cells used: {res.meta['n_cells']} of {res.meta['n_cells_total']} (excluded: no ERA5 level above the kite, i.e. high terrain)")
        print("network fallback (U100<3 m/s -> 1/7 law) fraction:", round(res.meta["network_fallback_fraction"], 3))
        print("config evidence:", res.meta["evidence"], "| saved to", out["dir"])
    elif a.cmd == "validate":
        from awe_atlas.era5pinn import validate
        from awe_atlas.era5pinn.model import Config
        pd.set_option("display.width", 220)
        out = validate.run_validation(a.years, n_profiles=a.profiles, cfg=Config(epochs=a.epochs), seeds=tuple(range(a.seeds)),
                                      n_boot=a.boot, buffer_deg=a.buffer_deg, regional=not a.no_regional, holdout=a.holdout)
        print("\n" + validate.headline(out))
        if len(out["regional"]):
            r = out["regional"]
            r = r[r.subset == "AWE band 150-500 m"]
            print("\nLeave-one-region-out (buffer %.1f deg), AWE band 150-500 m, RMSE m/s [95%% CI]:" % a.buffer_deg)
            for (reg, tst), g in r.groupby(["region", "test"], sort=False):
                print(f"  {reg} | {tst}")
                for _, x in g.iterrows():
                    print(f"      {x.model:22s} {x.rmse_ms:6.3f} [{x.rmse_lo:6.3f}, {x.rmse_hi:6.3f}]")
        print("\nsaved to outputs/validation/ ; tagged models in outputs/era5_pinn/ (era5_pinn_tr<year>)")
    elif a.cmd == "e3-heldout":
        from awe_atlas.e3 import heldout
        mask = None
        if not a.no_clip:
            from awe_atlas.dashboard import boundary, data as _D
            bpath = _D.files()["boundary"]
            if boundary.ensure_boundary(bpath):
                mask = lambda la, lo: boundary.inside_mask(la, lo, bpath)
            else:
                print("[e3-heldout] continuing WITHOUT clipping to India (the map would then show sea and neighbouring countries)")
        S = heldout.run_heldout(a.train, a.test, config_id=a.config, stride=a.stride, alt_step=a.alt_step, n_boot=a.boot, cell_mask=mask)
        print("\n" + heldout.headline(S))
        print("\n" + heldout.fallback_text(S["fallback"]))
        print("\nCapacity factor by season (best altitude, %):")
        print(S["seasons"].pivot(index="input", columns="month_sampled", values="mean_CF_pct_best_alt").round(2).to_string())
        print("\nsaved to", S["dir"])
    elif a.cmd == "india-boundary":
        from awe_atlas.dashboard import boundary, data as _D
        boundary.build_boundary(_D.files()["boundary"])
    elif a.cmd == "e1":
        from awe_atlas.e1 import compare
        r = compare.run_e1(a.years, n_boot=a.boot, min_niwe_points=a.min_niwe_points)
        print("\n" + compare.headline(r))
        print("\nsaved to", r["dir"])
    elif a.cmd == "dashboard-build":
        from awe_atlas.dashboard import build
        build.build(a.config, a.train, a.test, wdpa_dir=a.wdpa_dir, rebuild_gis=a.rebuild_gis)
        print("\nnow run:  python scripts/awe_cli.py dashboard-serve")
    elif a.cmd == "dashboard-serve":
        from awe_atlas.dashboard import api
        api.serve(a.port, open_browser=not a.no_browser)
    elif a.cmd == "dashboard-check":
        from awe_atlas.dashboard import service
        rt = service.load_runtime()
        rep = service.check_point(rt, a.lat, a.lon)
        c = rep.cell
        print(f"point {a.lat}, {a.lon} | nearest atlas cell {c['lat']:.2f}, {c['lon']:.2f} ({rep.cell_km:.0f} km) | place: {rep.place.get('display', '(geocoder unreachable)')}")
        print(f"verdict: {rep.verdict[0]} ({rep.verdict[1]}) | atlas CF {100 * c['CF_ERA5_PINN']:.1f} % | inside protected area: {[x['name'] for x in rep.inside] or 'no'}")
        if rep.live is None:
            print("LIVE FORECAST FAILED:", rep.live_error)
        else:
            h = rep.live["hourly"]
            print(f"live forecast OK: {len(h)} hours | boundary-layer height source: {rep.live['attrs']['blh_source']} | network used {rep.live['network_used_pct']:.0f} % of hours")
            print(h[["time_ist", "wind100_ms", "best_alt_m", "power_kW", "power_kW_powerlaw"]].head(8).round(2).to_string(index=False))
            print(rep.live["daily"].round(1).to_string(index=False))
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
