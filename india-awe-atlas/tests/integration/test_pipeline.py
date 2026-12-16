"""Integration: harmonised profiles -> analysis -> experiment record -> rerun reproducibility.
Uses the SYNTHETIC fixture only (isolated temporary directories)."""
import numpy as np
import pytest

from awe_atlas import pipeline
from awe_atlas.reporting import site_report


def test_pipeline_reproducible(synthetic_hourly_profiles):
    p = pipeline.store_profiles(synthetic_hourly_profiles, "SYNTHETIC", 22.0, 70.0, ["fixture"], ["synthetic"])
    cfg = {"lat": 22.0, "lon": 70.0, "profile_files": [str(p)], "heights": [100, 150, 200, 300, 400, 600],
           "awe_config_id": "demo-assumed-25m2", "objective": "annual_energy"}
    r1 = pipeline.run_site_analysis(cfg)
    r2 = pipeline.rerun(r1["experiment_id"])
    assert r1["experiment_id"] == r2["experiment_id"]
    t1, t2 = r1["energy"]["altitude_table"], r2["energy"]["altitude_table"]
    np.testing.assert_allclose(t1["mean_annual_energy_kWh"], t2["mean_annual_energy_kWh"], rtol=1e-12)
    assert r1["energy"]["optimum"]["altitude_m"] in (100, 150, 200, 300, 400, 600)
    assert r1["energy"]["uses_assumed_parameters"] is True
    rep = site_report.build_report({"lat": 22, "lon": 70}, {"summary": r1["profile_summary"]}, None, None, None, None, None, [])
    out = site_report.export(rep, "test")
    assert out["json"].exists() and out["markdown"].exists()


def test_rerun_detects_changed_input(synthetic_hourly_profiles):
    p = pipeline.store_profiles(synthetic_hourly_profiles.head(5000), "SYNTHETIC", 22.0, 70.0, ["fixture"], ["synthetic"])
    r = pipeline.run_site_analysis({"lat": 22.0, "lon": 70.0, "profile_files": [str(p)], "heights": [100, 200]})
    with open(p, "ab") as fh:
        fh.write(b"tamper")
    with pytest.raises(RuntimeError):
        pipeline.rerun(r["experiment_id"])
