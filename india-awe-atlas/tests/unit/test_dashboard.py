"""Code-correctness tests for the dashboard (protected-area build, live-forecast features and power, build step, app).
A small DUMMY ERA5-shaped dataset is used to exercise the code; no scientific result is ever taken from it."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from dummy_era5 import make_year  # noqa: E402

from awe_atlas.dashboard import data as D  # noqa: E402
from awe_atlas.dashboard import boundary, gis, live  # noqa: E402

G0 = 9.80665


# ------------------------------------------------------------------------------------------ live features
def test_dthdz_recovers_a_known_gradient():
    n = 3
    h = np.tile([110.0, 770.0, 1500.0], (n, 1))
    theta2 = np.full(n, 300.0)
    theta = theta2[:, None] + 0.010 * (h - 2.0)            # +10 K/km everywhere
    out = live.dthdz_300(h, theta, theta2, np.ones_like(h, bool) & (h <= 1000))
    assert out == pytest.approx(np.full(n, 10.0), abs=1e-6)
    # no level above ground -> NaN, and a lowest level below 300 m is used as the reference (gradient to that level)
    assert np.isnan(live.dthdz_300(h[:1], theta[:1], theta2[:1], np.zeros((1, 3), bool))[0])
    low = live.dthdz_300(np.array([[150.0]]), np.array([[301.0]]), np.array([300.0]), np.array([[True]]))
    assert low[0] == pytest.approx(1.0 / 148.0 * 1000.0)


def _frame_from_dummy(A, it, iy, ix, levels):
    """Forecast-shaped frame carrying exactly the numbers of one dummy ERA5 cell, so both feature builders can be compared."""
    nt = len(it)
    cols = {"s100": np.hypot(A["u100"][it, iy, ix], A["v100"][it, iy, ix]), "s10": np.hypot(A["u10"][it, iy, ix], A["v10"][it, iy, ix]),
            "t2m_C": A["t2m"][it, iy, ix] - 273.15, "sp_hPa": A["sp"][it, iy, ix] / 100.0, "blh": A["blh"][it, iy, ix]}
    for p in levels:
        j = int(np.where(A["plev_hpa"] == p)[0][0])
        cols[f"T{p}"] = A["t"][it, j, iy, ix] - 273.15
        cols[f"Z{p}"] = A["z"][it, j, iy, ix] / G0
    df = pd.DataFrame(cols, index=pd.to_datetime(A["time"][it]))
    return df


def test_live_features_match_the_training_features():
    from awe_atlas.e3 import engine
    A = make_year(5)
    # give the dummy atmosphere a constant potential-temperature gradient (4 K/km) so that "nearest level" and "interpolated to 300 m" agree
    zs_m_all = A["zs"] / G0
    h_agl = A["z"] / G0 - zs_m_all[:, None]
    theta = 300.0 + 0.004 * h_agl
    A["t"] = (theta * (A["plev_hpa"][None, :, None, None] / 1000.0) ** 0.2857).astype("f4")
    A["t2m"] = ((300.0 + 0.004 * 2.0) * (A["sp"] / 1e5) ** 0.2857).astype("f4")
    levels = tuple(int(p) for p in A["plev_hpa"])
    it = np.arange(0, len(A["time"]), 7)
    iy, ix = np.full(len(it), 6), np.full(len(it), 9)
    ref = engine.profile_inputs(A, it, iy, ix)
    df = _frame_from_dummy(A, it, iy, ix, levels)
    zs_m = float(A["zs"][0, 6, 9]) / G0
    got = live.compute_features(df, float(A["lat"][6]), float(A["lon"][9]), zs_m / 1000.0, float(np.log10(max(A["fsr"][0, 6, 9], 1e-4))),
                                blh_default_m=600.0, elevation_m=zs_m, levels=levels)
    cols = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]                  # every feature except dtheta/dz
    assert np.allclose(got["F"][:, cols], ref["F"][:, cols], atol=1e-4)
    assert np.allclose(got["F"][:, 5], 4.0, atol=0.05) and np.allclose(ref["F"][:, 5], 4.0, atol=0.05)   # both recover the 4 K/km gradient
    assert np.allclose(got["rho0"], ref["rho0"], rtol=1e-4)


def test_power_tables_match_the_engine_interpolation(tmp_path):
    from awe_atlas.awe.configurations import load_configurations
    from awe_atlas.awe.pumping_cycle import CycleParams, interpolate_power, power_table
    from awe_atlas.dashboard.build import RHO_GRID, WIND_GRID, make_tables
    cfg = load_configurations()["e4-tud-20kw-25m2"]
    alts = [150.0, 300.0, 450.0]
    t = make_tables(cfg, alts, "e4-tud-20kw-25m2")
    t.save(tmp_path / "t.npz")
    t = live.PowerTables.load(tmp_path / "t.npz")
    v = np.array([[4.0, 7.3, 10.1], [12.0, 6.0, 3.0]])
    rho = np.full_like(v, 1.05)
    got = t.power_w(v, rho)
    for k, a in enumerate(t.altitudes):
        ref = interpolate_power(power_table(CycleParams.from_config(cfg, operating_altitude_m=float(a)), WIND_GRID, RHO_GRID), v[:, k], rho[:, k])
        assert np.allclose(got[:, k], np.nan_to_num(ref), rtol=1e-9)
    assert t.power_w(np.array([[60.0, 60.0, 60.0]]), np.full((1, 3), 1.0)).sum() == 0.0     # outside the grid -> 0, never extrapolated


def test_fetch_forecast_parses_and_reports_problems():
    h = pd.date_range(pd.Timestamp.now("UTC").tz_localize(None).floor("h"), periods=200, freq="h")
    hourly = {"time": [x.strftime("%Y-%m-%dT%H:%M") for x in h], "wind_speed_100m": list(np.linspace(3, 9, 200)),
              "wind_speed_10m": [3.0] * 200, "temperature_2m": [30.0] * 200, "surface_pressure": [1000.0] * 200}
    for p in live.LEVELS:
        hourly[f"temperature_{p}hPa"] = [20.0] * 200
        hourly[f"geopotential_height_{p}hPa"] = [p * 1.0] * 200

    class R:
        def __init__(self, j, code=200):
            self.j, self.status_code = j, code

        def json(self):
            return self.j

    class S:
        def get(self, url, params=None, headers=None, timeout=None):
            if params.get("models") == "ecmwf_ifs":
                return R({"hourly": {"time": hourly["time"], "boundary_layer_height": [800.0] * 200}})
            return R({"hourly": hourly, "elevation": 120.0})
    df = live.fetch_forecast(23.0, 70.0, session=S())
    assert df.attrs["elevation_m"] == 120.0 and df.attrs["blh_source"].startswith("ECMWF IFS HRES") and df["blh"].iloc[0] == 800.0
    assert len(df) == 24 * 7 + 1

    class Bad:
        def get(self, *a, **k):
            return R({"error": True, "reason": "nope"}, 400)
    with pytest.raises(live.LiveUnavailable):
        live.fetch_forecast(23.0, 70.0, session=Bad())

    class NoBLH(S):
        def get(self, url, params=None, headers=None, timeout=None):
            if params.get("models") == "ecmwf_ifs":
                return R({"error": True, "reason": "unknown model"}, 400)
            return super().get(url, params, headers, timeout)
    d2 = live.fetch_forecast(23.0, 70.0, session=NoBLH())
    assert d2.attrs["blh_source"] == "none" and d2["blh"].isna().all()


# ------------------------------------------------------------------------------------------ protected areas
@pytest.fixture(scope="module")
def wdpa(tmp_path_factory):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box
    root = tmp_path_factory.mktemp("wdpa")
    rows = [  # name, desig, iucn, status, iso3, marine, box
        ("Alpha NP", "National Park", "II", "Designated", "IND", "0", box(75, 20, 76, 21)),
        ("Beta WLS", "Wildlife Sanctuary", "IV", "Designated", "IND", "0", box(70, 22, 71, 23)),
        ("Gamma proposed", "National Park", "II", "Proposed", "IND", "0", box(80, 10, 81, 11)),
        ("Delta abroad", "National Park", "II", "Designated", "PAK", "0", box(68, 30, 69, 31)),
        ("Epsilon sea", "Marine Park", "II", "Designated", "IND", "2", box(72, 8, 73, 9)),
        ("Zeta OECM", "Community reserve", "Not Reported", "Established", "IND", "0", box(85, 25, 85.5, 25.5)),
        ("Eta speck", "Sacred grove", "Not Reported", "Designated", "IND", "0", box(78, 15, 78.002, 15.002)),
    ]
    for part in range(3):
        d = root / f"WDPA_X_shp_{part}"
        d.mkdir()
        sel = rows[part::3]
        g = gpd.GeoDataFrame({"NAME_ENG": [r[0] for r in sel], "DESIG_ENG": [r[1] for r in sel], "IUCN_CAT": [r[2] for r in sel],
                              "STATUS": [r[3] for r in sel], "ISO3": [r[4] for r in sel], "MARINE": [r[5] for r in sel],
                              "SITE_TYPE": ["OECM" if "OECM" in r[0] else "PA" for r in sel]},
                             geometry=[r[6] for r in sel], crs="EPSG:4326")
        g.to_file(d / "WDPA_X_shp-polygons.shp")
        gpd.GeoDataFrame({"NAME_ENG": ["pt"]}, geometry=gpd.points_from_xy([77], [12]), crs="EPSG:4326").to_file(d / "WDPA_X_shp-points.shp")
    out = root / "out"
    info = gis.build_protected(root, out, verbose=False)
    return out, info


def test_build_filters_status_country_and_marine(wdpa):
    out, info = wdpa
    assert info["polygons_read_in_window"] == 7 and info["after_country_filter"] == 6
    assert info["kept"] == 4                                   # Alpha, Beta, Zeta (OECM), Eta; not proposed / marine / PAK
    names = {a["name"] for a in gis.Protected(out / "protected_areas.geojson").attrs}
    assert names == {"Alpha NP", "Beta WLS", "Zeta OECM", "Eta speck"}
    assert info["kept_oecm"] == 1


def test_point_checks_and_display_layer(wdpa):
    out, _ = wdpa
    P = gis.Protected(out / "protected_areas.geojson")
    assert [a["name"] for a in P.at(20.5, 75.5)] == ["Alpha NP"] and P.at(15.0, 70.0) == []
    a, km = P.nearest(23.5, 70.5)
    assert a["name"] == "Beta WLS" and 50 < km < 60            # 0.5 deg of latitude from the box edge is about 55 km
    flags = P.flag([20.5, 22.5, 10.5], [75.5, 70.5, 80.5])
    assert [f["name"] if f else None for f in flags] == ["Alpha NP", "Beta WLS", None]
    disp = json.loads((out / "protected_display.geojson").read_text())
    assert len(disp["features"]) == 1
    from shapely.geometry import Point, shape
    g = shape(disp["features"][0]["geometry"])
    assert g.contains(Point(75.5, 20.5)) and not g.contains(Point(78.001, 15.001))       # speck is below the display threshold, still in the detailed file
    assert any(a["name"] == "Eta speck" for a in P.attrs)


# ------------------------------------------------------------------------------------------ build + app
# ------------------------------------------------------------------------------------------ India outline
def _write_boundary(path):
    """A fake 'India': one big mainland rectangle and one small island (the island must not count)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    main = {"type": "Polygon", "coordinates": [[[69, 9], [87, 9], [87, 29], [69, 29], [69, 9]]]}
    island = {"type": "Polygon", "coordinates": [[[69.7, 7.7], [70.3, 7.7], [70.3, 8.3], [69.7, 8.3], [69.7, 7.7]]]}
    path.write_text(json.dumps({"type": "Feature", "properties": {}, "geometry": {"type": "MultiPolygon", "coordinates": [main["coordinates"], island["coordinates"]]}}))
    return path


def test_boundary_mask_keeps_the_mainland_and_drops_sea_neighbours_and_islands(tmp_path):
    b = _write_boundary(tmp_path / "india_boundary.geojson")
    lat = np.array([20.0, 30.0, 8.0, 9.05, 8.95, 8.85, 20.0])
    lon = np.array([76.0, 68.0, 70.0, 80.0, 80.0, 80.0, 87.05])
    got = boundary.inside_mask(lat, lon, b)
    assert got.tolist() == [True, False, False, True, True, False, True]      # island cell (8, 70) dropped; coast margin 0.1 deg keeps 8.95 and 87.05
    xs, ys = boundary.outline_xy(b)
    assert len(xs) == len(ys) and xs.count(None) == 2                          # two rings


def test_build_boundary_from_a_local_natural_earth_style_file(tmp_path):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box
    d = tmp_path / "gis"
    d.mkdir()
    g = gpd.GeoDataFrame({"ADM0_A3": ["IND", "PAK"], "ADMIN": ["India", "Pakistan"]}, geometry=[box(68, 8, 97, 37.1), box(60, 24, 68, 37)], crs="EPSG:4326")
    sub = tmp_path / "shp"
    sub.mkdir()
    g.to_file(sub / "ne_10m_admin_0_countries_ind.shp")
    import zipfile
    with zipfile.ZipFile(d / "ne_10m_admin_0_countries_ind.zip", "w") as z:
        for f in sub.iterdir():
            z.write(f, f.name)
    info = boundary.build_boundary(d / "india_boundary.geojson", verbose=False)
    assert info["bounds"][3] >= 37.0 and not info["warning"]                    # India only (Pakistan dropped), India's own northern extent
    assert boundary.inside_mask(np.array([20.0, 30.0]), np.array([80.0, 62.0]), d / "india_boundary.geojson").tolist() == [True, False]
    # a de facto style outline that stops near 35.5 N is flagged
    g2 = gpd.GeoDataFrame({"ADM0_A3": ["IND"]}, geometry=[box(68, 8, 97, 35.5)], crs="EPSG:4326")
    sub2 = tmp_path / "shp2"
    sub2.mkdir()
    g2.to_file(sub2 / "ne_10m_admin_0_countries_ind.shp")
    d2 = tmp_path / "gis2"
    d2.mkdir()
    with zipfile.ZipFile(d2 / "ne_10m_admin_0_countries_ind.zip", "w") as z:
        for f in sub2.iterdir():
            z.write(f, f.name)
    assert boundary.build_boundary(d2 / "india_boundary.geojson", verbose=False)["warning"]


@pytest.fixture(scope="module")
def built(tmp_path_factory, wdpa):
    xr = pytest.importorskip("xarray")
    from awe_atlas.era5pinn import dataset as ds
    from awe_atlas.era5pinn import validate
    from awe_atlas.era5pinn.model import Config
    from awe_atlas.e3 import heldout
    mp = pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp("proj")
    mp.setenv("AWE_OUTPUT_DIR", str(root / "outputs"))
    mp.setenv("AWE_DATA_DIR", str(root / "data"))
    years = {"2023": make_year(1), "2024": make_year(2), "2025": make_year(3)}
    samples = {y: ds.build_samples(A, n_profiles=6000, seed=i) for i, (y, A) in enumerate(years.items())}
    validate.run_validation(tuple(years), cfg=Config(epochs=1, batch=2048, n_colloc=128), seeds=(0,), n_boot=40, samples=samples, save=True,
                            verbose=False, holdout="2025", regional=False)
    mp.setattr(ds, "load_year", lambda y: years[str(y)])
    bpath = _write_boundary(root / "data" / "gis" / "india_boundary.geojson")
    heldout.run_heldout("all-but-2025", "2025", stride=2, alt_step=100.0, n_boot=30, verbose=False,
                        cell_mask=lambda la, lo: boundary.inside_mask(la, lo, bpath))
    # pretend three cells could not be evaluated (high terrain): the build must show them as "not evaluated", not lose them
    cr = root / "outputs" / "e3" / "e4-tud-20kw-25m2" / "heldout_trainall-but-2025_test2025" / "cell_results.csv"
    full = pd.read_csv(cr)
    full.iloc[3:].to_csv(cr, index=False)
    d = root / "data" / "raw" / "era5" / "2025"
    d.mkdir(parents=True)
    (d / "era5_pl_2025.nc").write_bytes(b"")
    A = years["2025"]
    sl = xr.Dataset({k: (("valid_time", "latitude", "longitude"), A[k2]) for k, k2 in (("z", "zs"), ("fsr", "fsr"), ("blh", "blh"))},
                    coords={"valid_time": A["time"], "latitude": A["lat"], "longitude": A["lon"]})
    sl.to_netcdf(d / "era5_sl_2025.nc")
    import shutil
    gis_out = wdpa[0]
    (root / "outputs" / "dashboard").mkdir(parents=True, exist_ok=True)
    for f in ("protected_areas.geojson", "protected_display.geojson", "protected_info.json"):
        shutil.copy(gis_out / f, root / "outputs" / "dashboard" / f)
    from awe_atlas.dashboard import build
    meta = build.build("e4-tud-20kw-25m2", "all-but-2025", "2025", verbose=False)
    yield root, meta
    mp.undo()


def test_build_writes_consistent_files(built):
    root, meta = built
    cells = D.load_cells()
    ev = cells["evaluated"]
    assert ev.sum() == meta["n_cells"] and (~ev).sum() == meta["n_cells_not_evaluated"] == 3
    assert {"protected", "pct_ERA5_PINN", "elev_km", "log10_z0", "blh_default_m", "in_india", "evaluated"} <= set(cells.columns)
    assert cells["in_india"].all() and boundary.inside_mask(cells["lat"], cells["lon"], D.files()["boundary"]).all()     # clipped: no sea, no neighbours
    elig = ev & ~cells["protected"]
    assert cells.loc[elig, "pct_ERA5_PINN"].between(0, 100).all() and cells.loc[~elig, "pct_ERA5_PINN"].isna().all()
    assert cells.loc[ev, "CF_ERA5_PINN"].between(0, 1).all() and cells.loc[~ev, "CF_ERA5_PINN"].isna().all()
    assert cells.loc[~ev, ["elev_km", "log10_z0", "blh_default_m"]].notna().all().all()
    t = live.PowerTables.load(D.files()["tables"])
    assert list(t.altitudes) == meta["altitudes_m"] and t.rated_W == meta["rated_power_W"]
    assert D.ready()[0] and meta["boundary_mask_used"]


def test_heldout_saves_the_fallback_split_and_the_per_cell_profile(built):
    root, meta = built
    d = root / "outputs" / "e3" / "e4-tud-20kw-25m2" / "heldout_trainall-but-2025_test2025"
    F = pd.read_csv(d / "fallback_split.csv")
    assert {"input", "altitude_m", "CF_pct", "CF_pct_from_fallback_hours", "CF_pct_from_network_hours", "share_of_hours_fallback"} <= set(F.columns)
    assert np.allclose(F["CF_pct_from_fallback_hours"] + F["CF_pct_from_network_hours"], F["CF_pct"])
    assert (F["CF_pct_from_fallback_hours"] >= -1e-9).all() and F["share_of_hours_fallback"].between(0, 1).all()
    # in the fallback hours the 1/7 law input and both networks use the same speeds, so they must earn the same there
    for a, g in F[F["input"].isin(["Power law 1/7", "ERA5 PINN", "NN (no physics)"])].groupby("altitude_m"):
        fb = g.set_index("input")["CF_pct_from_fallback_hours"]
        assert np.isclose(fb["Power law 1/7"], fb["ERA5 PINN"]) and np.isclose(fb["Power law 1/7"], fb["NN (no physics)"])
    from awe_atlas.e3 import heldout
    assert "fall back to the 1/7 law" in heldout.fallback_text(F)
    z = np.load(d / "cell_profile.npz")
    na, nc, nm = len(z["altitudes"]), len(z["lat"]), len(z["months"])
    assert z["cf_pinn"].shape == z["cf_era5"].shape == (na, nc, nm) and np.isclose(z["weights"].sum(), 1.0)
    cells = pd.read_csv(d / "cell_results.csv")
    # the season-weighted mean of the per-month profile reproduces the capacity factor at the best altitude in cell_results.csv
    ann = (z["cf_pinn"] * z["weights"][None, None, :]).sum(2)
    full = pd.read_csv(d / "cell_results.csv")
    key = {(round(a, 3), round(b, 3)): i for i, (a, b) in enumerate(zip(z["lat"], z["lon"]))}
    for r in full.head(5).itertuples():
        i = key[(round(r.lat, 3), round(r.lon, 3))]
        assert np.isclose(ann[:, i].max(), r.CF_ERA5_PINN, rtol=1e-4, atol=1e-6)


def test_a_cell_that_was_not_evaluated_gets_no_verdict_and_no_forecast(built):
    from awe_atlas.dashboard import service
    rt = service.load_runtime()
    ne = rt.cells[~rt.cells["evaluated"]]
    assert len(ne) == 3
    r = ne.iloc[0]
    rep = service.check_point(rt, float(r.lat), float(r.lon), fetch=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no forecast expected")), geocode=None)
    assert rep.not_evaluated and rep.verdict[0] == "No verdict" and rep.live is None


@pytest.fixture(autouse=True)
def coarse_dummy_grid(monkeypatch, request):
    monkeypatch.setattr(D, "MAX_CELL_DISTANCE_KM", 400.0)      # the dummy grid is 2 degrees wide; the real atlas uses 60 km
    if "built" in request.fixturenames:
        # a project-wide conftest may point AWE_OUTPUT_DIR / AWE_DATA_DIR at a fresh temp folder for every test; the module-scoped
        # `built` fixture wrote into its own folder, so every test that uses it must look there again
        root = request.getfixturevalue("built")[0]
        monkeypatch.setenv("AWE_OUTPUT_DIR", str(root / "outputs"))
        monkeypatch.setenv("AWE_DATA_DIR", str(root / "data"))


def _fake_fetch(lat, lon, **kw):
    t = pd.date_range(pd.Timestamp.now("UTC").tz_localize(None).floor("h"), periods=24 * 7 + 1, freq="h")
    n = len(t)
    s = 7.0 + 3.0 * np.sin(np.arange(n) / 24 * 2 * np.pi)
    elev = 300.0
    cols = {"s100": s, "s10": s * 0.6, "t2m_C": 30 + 4 * np.sin(np.arange(n) / 24 * 2 * np.pi), "sp_hPa": np.full(n, 970.0), "blh": np.full(n, np.nan)}
    for p, z in ((1000, 110), (925, 770), (850, 1480), (700, 3150)):
        cols[f"T{p}"] = np.full(n, 25.0 - 0.0065 * z)
        cols[f"Z{p}"] = np.full(n, float(z))
    df = pd.DataFrame(cols, index=t)
    df.attrs.update(elevation_m=elev, blh_source="none", model="fake", fetched_utc="now")
    return df


def test_check_point_end_to_end_with_a_fake_forecast(built):
    from awe_atlas.dashboard import service
    rt = service.load_runtime()
    assert rt.model is not None, rt.model_error
    rep = service.check_point(rt, 21.5, 76.0, fetch=_fake_fetch, geocode=lambda a, b: {"country_code": "IN", "state": "X"})
    assert rep.live is not None, rep.live_error
    h = rep.live["hourly"]
    assert len(h) == 169 and (h["power_kW"] >= 0).all() and h["power_kW"].max() <= rt.meta["rated_power_W"] / 1000.0 + 1e-6
    assert set(h["best_alt_m"].unique()) <= set(rt.tables.altitudes)
    assert rep.live["blh_from_model_pct"] == 0.0 and rep.live["network_used_pct"] > 90
    assert len(rep.live["daily"]) >= 7
    far = service.check_point(rt, 33.0, 97.0, fetch=_fake_fetch, geocode=None)
    assert far.outside_atlas and far.verdict[0] == "No verdict"
    out = service.check_point(rt, 21.5, 76.0, fetch=_fake_fetch, geocode=lambda a, b: {"country_code": "PK"})
    assert out.verdict[0] == "No verdict"


def test_live_chain_reproduces_the_e3_engine(built):
    """Feed one dummy ERA5 cell through the live pipeline as if it were a forecast; the power must equal the E3 engine's for the same
    cell and times (same network, same tables, same density rule). The atmosphere is given a constant 4 K/km gradient so that the
    interpolated and nearest-level stability features agree."""
    from awe_atlas.e3 import engine
    from awe_atlas.era5pinn.model import ERA5ProfilePINN
    A = make_year(7)
    h_agl = A["z"] / G0 - (A["zs"] / G0)[:, None]
    A["t"] = ((300.0 + 0.004 * h_agl) * (A["plev_hpa"][None, :, None, None] / 1000.0) ** 0.2857).astype("f4")
    A["t2m"] = ((300.0 + 0.008) * (A["sp"] / 1e5) ** 0.2857).astype("f4")
    res = engine.run([A], config_id="e4-tud-20kw-25m2", stride=2, alt_step=100.0, pinn_name="era5_pinn_trall-but-2025",
                     nn_name="era5_nn_nophysics_trall-but-2025", verbose=False)
    model = ERA5ProfilePINN.load("era5_pinn_trall-but-2025")
    tables = live.PowerTables.load(D.files()["tables"])
    assert np.allclose(res.altitudes, tables.altitudes)
    levels = tuple(int(p) for p in A["plev_hpa"])
    k = engine.MODES.index("ERA5 PINN")
    for c in (0, len(res.cells) // 2, len(res.cells) - 1):
        iy, ix = int(res.cells.i_lat[c]), int(res.cells.i_lon[c])
        it = np.arange(len(A["time"]))
        df = _frame_from_dummy(A, it, np.full(len(it), iy), np.full(len(it), ix), levels)
        zs_m = float(A["zs"][0, iy, ix]) / G0
        out = live.forecast_power(model, tables, df, float(A["lat"][iy]), float(A["lon"][ix]), zs_m / 1000.0, float(np.log10(0.1)), 600.0, elevation_m=zs_m)
        assert np.allclose(out["power_net_W"], res.power_w[k, :, c, :].T, rtol=2e-3, atol=2.0), c


def test_protected_point_gets_the_excluded_verdict(built):
    from awe_atlas.dashboard import service
    rt = service.load_runtime()
    rep = service.check_point(rt, 20.5, 75.5, fetch=_fake_fetch, geocode=None, with_live=False)
    assert rep.inside and rep.verdict[0] == "Excluded"


def test_live_failure_is_reported_not_raised(built):
    from awe_atlas.dashboard import service

    def broken(lat, lon, **kw):
        raise live.LiveUnavailable("no network")
    rt = service.load_runtime()
    rep = service.check_point(rt, 14.0, 77.0, fetch=broken, geocode=None)
    assert rep.live is None and "no network" in rep.live_error and np.isfinite(rep.annual_kwh_pinn)


def test_the_api_serves_the_page_data_and_answers_a_check(built, monkeypatch):
    import threading
    import urllib.error
    import urllib.request

    from awe_atlas.dashboard import api
    from awe_atlas.dashboard import live as L
    monkeypatch.setattr(L, "fetch_forecast", _fake_fetch)
    monkeypatch.setattr(L, "reverse_geocode", lambda a, b, **k: {"place": "Testpur", "state": "Testland", "country": "India", "country_code": "IN"})
    api._state.clear()
    api._geocode.cache_clear()
    srv = api.make_server(0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def get(path):
        try:
            with urllib.request.urlopen(base + path, timeout=60) as r:
                return r.status, json.loads(r.read().decode("utf-8")) if r.headers["Content-Type"].startswith("application/json") else r.read()
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))
    try:
        code, meta = get("/api/meta")
        assert code == 200 and meta["n_cells"] > 0 and meta["boundary"] and meta["has_outline"] and meta["rated_kW"] == 20.0
        code, atlas = get("/api/atlas")
        n = len(atlas["lat"])
        assert code == 200 and n > 0 and all(len(atlas[k]) == n for k in ("lon", "st", "cf", "mwh", "alt", "lo", "hi", "pct", "pn"))
        assert set(atlas["st"]) <= {0, 1, 2} and 2 in atlas["st"] and atlas["step"] > 0           # the not-evaluated cells are in the payload
        assert all(c is None for c, st_ in zip(atlas["cf"], atlas["st"]) if st_ == 2)             # ... without values
        # a point in the middle of the dummy atlas: static answer first, then the live part
        la, lo = float(np.mean(atlas["lat"])), float(np.mean(atlas["lon"]))
        code, r = get(f"/api/check?lat={la}&lon={lo}&live=0")
        assert code == 200 and r["verdict"] in ("Very good", "Good", "Moderate", "Weak", "Excluded", "No verdict") and "live" not in r
        code, r = get(f"/api/check?lat={la}&lon={lo}&live=1")
        assert code == 200 and r["place"]["place"] == "Testpur"
        if not r["outside_atlas"] and not r["not_evaluated"]:
            assert r["live"]["t"] and len(r["live"]["power"]) == len(r["live"]["t"]) and r["live"]["daily"] and r["atlas"]["cf_pct"] >= 0
        if not r["outside_atlas"] and not r["not_evaluated"] and "profile" in r:
            pr = r["profile"]
            assert len(pr["pinn"]) == len(pr["era5"]) == len(pr["altitudes"]) and len(pr["pinn_season"]) == len(pr["months"])
            assert abs(max(pr["pinn"]) - r["atlas"]["cf_pct"]) < 1e-3
        assert get("/api/check?lat=abc&lon=1")[0] == 400 and get("/api/check?lat=95&lon=1")[0] == 400
        assert get("/api/nonsense")[0] == 404
        code, res = get("/api/results")
        assert code == 200 and "e3" in res and res["e3"]["comparison"] and res["train"] == meta["train"]
        assert get("/api/outline")[0] == 200
        # the page itself (only when it has been built) and no path traversal
        if (api.WEB_DIST / "index.html").exists():
            code, body = get("/")
            assert code == 200 and b"root" in body
            assert get("/..%2f..%2fREADME.md")[0] in (200, 403, 404)
            code, body = get("/..%2f..%2fsetup.py")
            assert not (code == 200 and b"setup(" in body)
    finally:
        srv.shutdown()
        srv.server_close()
