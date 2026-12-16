import json

import numpy as np
import pandas as pd
import pytest

from awe_atlas.awe.configurations import load_configurations
from awe_atlas.data_acquisition import igra
from awe_atlas.experimental import kite_import, sensor_processing
from awe_atlas.gis import airspace, site_screening
from awe_atlas.gis.vector import distance_to_feature_m, feature_contains, read_features
from awe_atlas.uncertainty import monte_carlo
from awe_atlas.uncertainty.sensitivity import sensitivity_table
from awe_atlas.utils import provenance


def test_station_list_parse(synthetic_station_list):
    st = igra.parse_station_list(synthetic_station_list)
    ind = igra.indian_stations(st)
    assert len(st) == 3 and len(ind) == 2
    assert ind.iloc[0]["lat"] == pytest.approx(28.5833) and ind.iloc[0]["last_year"] == 2024


def test_sounding_parse(synthetic_igra_text):
    df = igra.parse_soundings(synthetic_igra_text)
    assert df["nominal_time_utc"].nunique() == 2 and len(df) == 6
    first = df.iloc[0]
    assert first["pressure_pa"] == 101000 and first["temp_c"] == pytest.approx(25.0) and first["wspd_ms"] == pytest.approx(3.0)
    assert df.iloc[3]["wspd_ms"] != df.iloc[3]["wspd_ms"]          # -9999 -> NaN
    assert np.isnan(df.iloc[5]["wspd_ms"])                          # -8888 removed -> NaN
    # release time 2315 on 2020-01-01 for nominal 00 UTC -> observation time uses release time
    assert df.iloc[0]["release_time_utc"] == pd.Timestamp("2020-01-01 23:15")
    assert pd.isna(df.iloc[4]["release_time_utc"]) is False  # 1199 -> hour 11, minutes missing
    d = igra.add_derived(df, station_elevation_m=50.0)
    assert d.iloc[0]["u_ms"] == pytest.approx(3.0) and abs(d.iloc[0]["v_ms"]) < 1e-9   # 270 deg (westerly)
    a = igra.audit(d)
    assert a["n_soundings"] == 2


def test_provenance_immutable(tmp_path):
    p = provenance.store_raw_bytes(b"abc", "x/file.txt")
    assert provenance.store_raw_bytes(b"abc", "x/file.txt") == p
    with pytest.raises(provenance.RawFileConflict):
        provenance.store_raw_bytes(b"different", "x/file.txt")


def test_experiment_registry_idempotent():
    cfg = {"a": 1, "b": [1, 2]}
    e1 = provenance.register_experiment("t", cfg, {"f": "abc"})
    e2 = provenance.register_experiment("t", {"b": [1, 2], "a": 1}, {"f": "abc"})
    assert e1 == e2 and provenance.get_experiment(e1)["config_json"] == cfg


def test_monte_carlo_reproducible_and_sensitivity():
    cfg = load_configurations()["demo-assumed-25m2"]
    idx = pd.date_range("2021-01-01", periods=500, freq="h")
    v = pd.Series(np.random.default_rng(0).weibull(2, 500) * 9, index=idx)
    r1 = monte_carlo.run(cfg, v, 1.2, altitude_m=200, n=25, seed=3, wind_scale_spec={"type": "normal", "mean": 1, "sd": 0.05})
    r2 = monte_carlo.run(cfg, v, 1.2, altitude_m=200, n=25, seed=3, wind_scale_spec={"type": "normal", "mean": 1, "sd": 0.05})
    assert r1["summary"] == r2["summary"]
    s = r1["summary"]
    assert s["P90_kWh"] <= s["P50_kWh"] <= s["P10_kWh"]
    tab, r2_lin = sensitivity_table(r1["samples"])
    assert "wind_speed_scale" in tab["parameter"].tolist() and np.isfinite(r2_lin)


def test_ranking_stability():
    out = monte_carlo.ranking_stability({"A": np.array([3, 3, 1.0]), "B": np.array([2, 2, 2.0])})
    assert out.loc["A", "P(rank=1)"] == pytest.approx(2 / 3)


def write_geojson(path, feats):
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return path


def test_vector_geometry(tmp_path):
    sq = {"type": "Feature", "properties": {"name": "box"}, "geometry": {"type": "Polygon",
          "coordinates": [[[70, 20], [71, 20], [71, 21], [70, 21], [70, 20]]]}}
    f = read_features(write_geojson(tmp_path / "a.geojson", [sq]))[0]
    assert feature_contains(f, 70.5, 20.5) and not feature_contains(f, 72, 20.5)
    d = distance_to_feature_m(f, 71.1, 20.5)
    assert 10_000 < d < 11_000  # ~0.1 deg lon at 20.5N ~ 10.4 km


def test_airspace_screening_never_permission(tmp_path):
    lp = write_geojson(tmp_path / "zone.geojson", [{"type": "Feature", "properties": {"name": "SYNTHETIC zone"},
                       "geometry": {"type": "Polygon", "coordinates": [[[70, 20], [71, 20], [71, 21], [70, 21], [70, 20]]]}}])
    airspace.save_layer_meta(lp, airspace.AirspaceLayerMeta("zone", "SYNTHETIC-TEST-DOC", "2026-01-01", valid_until="2026-02-01"))
    r = airspace.screen([lp], 75.0, 25.0)
    assert r["category"] == "no_hit_in_imported_layers" and "not an aviation clearance" in r["disclaimer"]
    r = airspace.screen([lp], 70.5, 20.5)
    assert r["hits"][0]["layer_status"] == "outdated"
    assert airspace.screen([], 70.5, 20.5)["category"] == "not_assessed"


def test_feasibility_never_from_missing_data():
    s = site_screening.combine({"landcover": None, "protected_areas": None, "airspace": None})
    f = site_screening.classify_feasibility(s, True, 5000.0, False, True)
    assert f["status"] == "Insufficient data for assessment"
    s = site_screening.combine({"landcover": {"screening_role": "physical_exclusion_onshore", "class_name": "Permanent water bodies"}})
    assert site_screening.classify_feasibility(s, True, 5000.0, False, True)["status"].startswith("Not suitable")
    s = site_screening.combine({"landcover": {"screening_role": "indicator", "class_name": "Cropland"},
                                "protected_areas": {"n_within_buffer": 0, "hits": []},
                                "airspace": {"hits": [], "category": "no_hit_in_imported_layers"}})
    f = site_screening.classify_feasibility(s, True, 5000.0, True, True)
    assert f["status"] == "Conditionally suitable"


def test_composite_score_transparent():
    m = {"A": {"energy": 10.0, "dist": 1.0}, "B": {"energy": 5.0, "dist": 10.0}}
    r = site_screening.composite_score(m, {"energy": 1, "dist": 1}, {"energy": True, "dist": False})
    assert r["scores"]["A"] == pytest.approx(1.0) and r["scores"]["B"] == pytest.approx(0.0)


def test_kite_import_and_baro():
    raw = pd.DataFrame({"Timestamp": pd.date_range("2024-03-01 10:00", periods=5, freq="1s").astype(str),
                        "Lat": 22.0, "Lon": 70.0 + np.arange(5) * 1e-5, "Pressure": [101325, 101300, 101200, 101100, 101000.0]})
    m = kite_import.guess_mapping(raw.columns)
    assert m["time_utc"] == "Timestamp" and m["baro_pressure_pa"] == "Pressure"
    df = kite_import.apply_mapping(raw, m, source_timezone="Asia/Kolkata")
    assert df["time_utc"].iloc[0] == pd.Timestamp("2024-03-01 04:30")
    out, qc = sensor_processing.process(df, launch={"p_ref_pa": 101325, "t_ref_c": 15})
    assert out["baro_alt_agl_m"].iloc[-1] == pytest.approx(27.3, abs=0.5)  # ~8.4 m/hPa near sea level
    assert "not atmospheric wind" in qc["limitations"][0]


def test_sounding_parse_filters(synthetic_igra_text):
    assert igra.parse_soundings(synthetic_igra_text, min_year=2021).empty
    d = igra.parse_soundings(synthetic_igra_text, max_gph_m=900)
    assert d["gph_m"].max() <= 900 and len(d) < len(igra.parse_soundings(synthetic_igra_text))
