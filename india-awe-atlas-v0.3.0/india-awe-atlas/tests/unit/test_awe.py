import numpy as np
import pandas as pd
import pytest

from awe_atlas.awe import aerodynamics as aero
from awe_atlas.awe.configurations import load_configurations, validate_parameter_record
from awe_atlas.awe.energy import energy_timeseries, summarise_energy
from awe_atlas.awe.pumping_cycle import CycleParams, IncompleteConfiguration, cycle_performance, tether_force


def demo():
    return load_configurations()["demo-assumed-25m2"]


def test_aero_hand_calculation():
    # q = 0.5*1.2*10^2 = 60 Pa ; L = 60*20*0.8 = 960 N ; D = 60*20*0.2 = 240 N
    assert aero.dynamic_pressure(1.2, 10) == pytest.approx(60)
    assert aero.lift(1.2, 10, 20, 0.8) == pytest.approx(960)
    assert aero.drag(1.2, 10, 20, 0.2) == pytest.approx(240)
    assert aero.resultant_force(1.2, 10, 20, 0.8, 0.2) == pytest.approx(np.hypot(960, 240))


def test_tether_force_hand_calculation():
    # rho=1.2, v=10, f=0, beta=0, S=20, CL=0.8, CD=0.2 -> 0.5*1.2*20*sqrt(.68)*(1+16)*100
    F = tether_force(1.2, 10.0, 0.0, 0.0, 20.0, 0.8, 0.2)
    assert F == pytest.approx(0.5 * 1.2 * 20 * np.sqrt(0.68) * 17 * 100)
    assert tether_force(1.2, 10.0, 1.0, 0.0, 20, 0.8, 0.2) == 0.0  # reeling at wind speed -> no force


def test_partial_published_config_refuses():
    with pytest.raises(IncompleteConfiguration):
        CycleParams.from_config(load_configurations()["tud-v3-25m2-partial"])


def test_cycle_accounts_for_retraction_and_limits():
    p = CycleParams.from_config(demo())
    r = cycle_performance(p, np.array([8.0, 12.0, 30.0]), 1.2)
    op = r["P_cycle_W"] > 0
    assert op[:2].all() and not op[2]                      # above cut-out
    # net cycle energy < generator output during reel-out (retraction consumes energy)
    assert np.all(r["E_cycle_J"][:2] < p.eta_g * r["E_out_mech_J"][:2])
    assert np.all(r["F_o"][:2] <= p.F_max + 1e-6) and np.all(r["P_out_peak_W"][:2] <= p.P_rated + 1e-6)
    assert np.all(r["P_cycle_W"][:2] < r["P_out_peak_W"][:2])  # average < peak


def test_energy_not_peak_times_hours():
    p = CycleParams.from_config(demo())
    idx = pd.date_range("2021-01-01", "2021-12-31 23:00", freq="h")
    v = pd.Series(np.full(len(idx), 10.0), index=idx)
    ts = energy_timeseries(v, 1.2, p)
    s = summarise_energy(ts)
    e = s["annual"]["energy_kWh"].iloc[0]
    assert e < p.P_rated * 8760 / 1000 * 0.9
    assert e == pytest.approx(ts["P_cycle_W"].iloc[0] * len(idx) / 1000.0)
    assert s["capacity_factor"] == pytest.approx(ts["P_cycle_W"].iloc[0] / p.P_rated)


def test_missing_wind_not_zero():
    p = CycleParams.from_config(demo())
    idx = pd.date_range("2021-01-01", periods=4, freq="h")
    ts = energy_timeseries(pd.Series([10, np.nan, 10, 10], index=idx, dtype=float), 1.2, p)
    assert np.isnan(ts["P_cycle_W"].iloc[1]) and ts["state"].iloc[1] == 0


def test_parameter_record_validation():
    assert validate_parameter_record({"value": 1.0, "source": ""})
    assert not validate_parameter_record({"value": 1.0, "source": "x", "evidence": "published",
                                          "uncertainty": {"type": "uniform", "low": 0.5, "high": 1.5}})
