import numpy as np
import pandas as pd
import pytest

from awe_atlas.validation import circular_statistics as cs
from awe_atlas.validation.matching import match_profiles, match_times
from awe_atlas.validation.metrics import scalar_metrics, validate_pairs


def test_angular_error_wraps():
    assert cs.angular_error(10, 350) == pytest.approx(20)
    assert cs.angular_error(350, 10) == pytest.approx(-20)
    assert cs.angular_error(180, 0) == pytest.approx(-180)


def test_circular_mean_across_north():
    assert cs.circular_mean([350, 10]) == pytest.approx(0.0, abs=1e-9) or cs.circular_mean([350, 10]) == pytest.approx(360.0)


def test_direction_metrics_not_naive():
    m = cs.direction_error_metrics([355, 5], [5, 355])
    assert m["mae_deg"] == pytest.approx(10)


def test_scalar_metrics():
    r = scalar_metrics([2, 4, 6, np.nan], [1, 3, 5, 7])
    assert r["n"] == 3 and r["n_missing"] == 1 and r["mbe"] == pytest.approx(1) and r["rmse"] == pytest.approx(1)


def test_match_times_tolerance():
    tm = match_times(pd.to_datetime(["2020-01-01 23:15", "2020-01-02 11:00"]),
                     pd.date_range("2020-01-01", periods=48, freq="h"), pd.Timedelta(minutes=30))
    assert tm["matched"].tolist() == [True, True]
    tm = match_times(pd.to_datetime(["2020-01-01 23:45"]), pd.date_range("2020-01-01", periods=3, freq="3h"),
                     pd.Timedelta(minutes=30))
    assert not tm["matched"].iloc[0]


def test_match_profiles_no_extrapolation():
    t = pd.Timestamp("2020-01-01 00:00")
    model = pd.DataFrame({"time_utc": t, "height_agl_m": [20.0, 200.0, 1000.0], "u_ms": [1, 2, 3.0], "v_ms": [0, 0, 0.0]})
    obs = pd.DataFrame({"obs_time_utc": t, "height_agl_m": [10.0, 100.0, 500.0, 2000.0], "u_ms": [1, 1.5, 2.5, 4],
                        "v_ms": 0.0, "wind_ok": True})
    pairs, st = match_profiles(model, obs)
    assert len(pairs) == 2 and st["n_levels_outside_model_range"] == 2


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(0)
    t = pd.date_range("2020-01-01", periods=200, freq="12h")
    obs = rng.uniform(2, 15, 200)
    p = pd.DataFrame({"obs_time": t, "spd_obs": obs, "spd_mod": obs + 0.5 + rng.normal(0, 1, 200),
                      "u_obs": obs, "v_obs": 0.0, "u_mod": obs + 0.5, "v_mod": 0.0, "dir_obs": 270.0, "dir_mod": 270.0})
    r = validate_pairs(p, n_boot=200, block_days=5)
    lo, hi = r["speed"]["mbe_ci95"]
    assert lo < r["speed"]["mbe"] < hi
