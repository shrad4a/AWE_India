"""Code-correctness tests for the validation design, E3 held-out summary and E1. They use a small DUMMY ERA5-shaped
dataset (dummy_era5.py) to test the code paths only; no scientific result is ever taken from it."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from dummy_era5 import make_year  # noqa: E402

from awe_atlas.era5pinn import dataset as ds  # noqa: E402
from awe_atlas.era5pinn import validate  # noqa: E402
from awe_atlas.era5pinn.model import Config, evaluate_rows, power_law  # noqa: E402


@pytest.fixture(scope="module")
def samples():
    return {"2023": ds.build_samples(make_year(1), n_profiles=6000, seed=0), "2024": ds.build_samples(make_year(2), n_profiles=6000, seed=1)}


def test_regions_do_not_overlap():
    pts = [(la, lo) for la in np.arange(5, 40, 0.25) for lo in np.arange(65, 100, 0.25)]
    for la, lo in pts:
        hits = sum(a <= la < b and c <= lo < d for a, b, c, d in validate.REGIONS.values())
        assert hits <= 1


def test_buffer_excludes_neighbours(samples):
    S = samples["2023"]
    rm = validate.region_masks(S, buffer_deg=2.0)
    for inside, near in rm.values():
        assert not (inside & ~near).any()


def test_score_matches_repo_evaluate_rows(samples):
    S = samples["2024"]
    df, _ = validate.score_models(S, S["keep"], {"1/7 power law": [power_law(1 / 7)]}, n_boot=50)
    r = df[(df.subset == "AWE band 150-500 m")].iloc[0]
    ref = evaluate_rows(S, S["keep"], power_law(1 / 7), (150, 500))
    assert r.rmse_ms == pytest.approx(ref["rmse_ms"]) and r.bias_ms == pytest.approx(ref["bias_ms"]) and r.n_rows == ref["n"]


def test_bootstrap_interval_contains_estimate_and_is_paired(samples):
    S = samples["2024"]
    pl = power_law(1 / 7)
    worse = lambda F, z: (pl(F, z)[0] * 1.2, pl(F, z)[1])  # noqa: E731
    df, diff = validate.score_models(S, S["keep"], {"1/7 power law": [pl], "ERA5 PINN": [worse]}, n_boot=300)
    for _, r in df.iterrows():
        assert r.rmse_lo <= r.rmse_ms <= r.rmse_hi
    d = diff[(diff.subset == "AWE band 150-500 m") & (diff.comparison == "ERA5 PINN minus 1/7 power law")].iloc[0]
    assert d.delta_rmse_ms > 0 and d.lo > 0 and d.p_first_better == 0.0


def test_run_validation_both_directions(samples, tmp_path, monkeypatch):
    monkeypatch.setenv("AWE_OUTPUT_DIR", str(tmp_path))
    out = validate.run_validation(("2023", "2024"), cfg=Config(epochs=1, batch=2048, n_colloc=128), seeds=(0,), n_boot=50,
                                  samples=samples, save=True, verbose=False)
    b = out["bidirectional"]
    assert set(zip(b.train_years, b.test_year)) == {("2023", "2024"), ("2024", "2023")}
    assert (tmp_path / "era5_pinn" / "era5_pinn_tr2023.npz").exists() and (tmp_path / "era5_pinn" / "era5_pinn_tr2024.npz").exists()
    assert len(out["regional"]) > 0


def test_season_weights_sum_to_one():
    from awe_atlas.e3.heldout import SEASON_DAYS, weights_for
    assert sum(SEASON_DAYS.values()) == 365
    w = weights_for([1, 4, 8, 11])
    assert sum(w.values()) == pytest.approx(1.0) and w[8] > w[11]


def test_holdout_trains_on_the_other_years_pooled(samples, tmp_path, monkeypatch):
    monkeypatch.setenv("AWE_OUTPUT_DIR", str(tmp_path))
    three = dict(samples)
    three["2025"] = ds.build_samples(make_year(3), n_profiles=6000, seed=2)
    out = validate.run_validation(("2023", "2024", "2025"), cfg=Config(epochs=1, batch=2048, n_colloc=128), seeds=(0,), n_boot=50,
                                  samples=three, save=True, verbose=False, holdout="2025", regional=False)
    b = out["bidirectional"]
    assert set(zip(b.train_years, b.test_year)) == {("2023+2024", "2025")}
    assert (tmp_path / "era5_pinn" / "era5_pinn_trall-but-2025.npz").exists()
