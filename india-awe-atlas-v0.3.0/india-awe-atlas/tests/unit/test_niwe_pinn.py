import numpy as np
import pandas as pd
import pytest

from awe_atlas.ml import pinn_profile as pp
from awe_atlas.ml import profile_dataset as pdset
from awe_atlas.niwe import reader
from awe_atlas.niwe.atlas import PowerLawProfile, compute_atlas, load_latest, weibull_bin_probs
from tests.conftest import write_synthetic_niwe


def test_niwe_detect_and_standardise(isolated_dirs):
    p = write_synthetic_niwe(reader.niwe_dir() / "niwe.csv", n=500)
    m = reader.detect_columns(reader.peek(p).columns)
    assert m["speed"].startswith("Mean Wind Speed") and m["k"].startswith("Weibull Shape") and m["A"].startswith("Weibull Scale")
    assert m["wpd"].startswith("Mean Wind Power") and m["density"].startswith("Mean Air Density")
    ch = next(reader.iter_chunks(p))
    assert len(ch) == 500 and ch["elev_m"].between(-50, 1500).all()


def test_niwe_zip_and_nearest(isolated_dirs):
    import zipfile
    p = write_synthetic_niwe(isolated_dirs / "x.csv", n=300)
    z = reader.niwe_dir() / "niwe.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.write(p, "150m_Map_Data_A_to_G.csv")
        zf.writestr("metadata_150m.txt", "SYNTHETIC metadata")
    assert reader.zip_metadata(z) == "SYNTHETIC metadata"
    df = pd.read_csv(p)
    q = reader.nearest_points([df.Latitude[5]], [df.Longitude[5]], z)
    assert q["distance_km"].iloc[0] < 1e-6


def test_weibull_bins_sum_to_one():
    f = weibull_bin_probs([2.0, 1.5], [7.0, 9.0])
    assert np.allclose(f.sum(1), 1.0, atol=1e-3)


def test_atlas_150_only_and_with_profile(isolated_dirs):
    write_synthetic_niwe(reader.niwe_dir() / "niwe.csv", n=2000)
    r = compute_atlas("demo-assumed-25m2", [150], None)
    assert r["top"]["E_best_kWh"].is_monotonic_decreasing and (r["top"]["best_height_m"] == 150).all()
    # windier points must rank higher
    assert r["top"]["speed150"].head(50).mean() > r["top"]["speed150"].tail(50).mean()
    r2 = compute_atlas("demo-assumed-25m2", [150, 300], PowerLawProfile(0.2))
    assert (r2["top"]["E_300m_kWh"] > r2["top"]["E_150m_kWh"]).mean() > 0.5
    assert load_latest()["meta"]["profile_model"].startswith("power law")
    with pytest.raises(ValueError):
        compute_atlas("demo-assumed-25m2", [300], None)


def test_igra_training_table_and_pinn(synthetic_igra_network):
    tab, aud = pdset.build_training_table(min_last_year=2023)
    assert (aud["status"] == "ok").all() and tab["station_id"].nunique() == 6
    r300 = tab[tab.height_m == 400].set_index("station_id")["ratio"]
    assert r300["INM00090006"] > r300["INM00090001"]          # stronger shear station recovered
    cfg = pp.PINNConfig(epochs=400, hidden=12)
    res = pp.train_and_save(tab, cfg, n_folds=3)
    assert set(res["summary"].index) >= {"PINN", "NN without physics (ablation)", "power law 1/7", "fitted power law"}
    m = pp.PINNProfile.load()
    assert np.allclose(m.ratio([20.0], [75.0], [100.0], [150.0]), 1.0)   # hard anchor at 150 m
    rr = m.ratio(np.full(4, 20.0), np.full(4, 75.0), np.full(4, 100.0), np.array([20, 100, 400, 1000.0]))
    assert np.all(np.diff(rr) > 0) and rr[0] > 0
