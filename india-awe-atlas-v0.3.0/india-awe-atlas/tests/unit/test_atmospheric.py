import numpy as np
import pandas as pd
import pytest

from awe_atlas.atmospheric import shear, veer
from awe_atlas.atmospheric import vertical_reconstruction as vr
from awe_atlas.atmospheric import wind_profiles as wp
from awe_atlas.atmospheric.wind_calculations import air_density, uv_from_speed_direction, wind_direction_met, wind_speed
from awe_atlas.utils.units import G0, R_DRY


class TestWind:
    def test_speed(self):
        assert wind_speed(3, 4) == pytest.approx(5)

    @pytest.mark.parametrize("u,v,expected", [(5, 0, 270), (-5, 0, 90), (0, 5, 180), (0, -5, 0), (1, 1, 225), (-1, -1, 45)])
    def test_meteorological_direction(self, u, v, expected):
        assert wind_direction_met(u, v) == pytest.approx(expected)

    def test_calm_direction_undefined(self):
        assert np.isnan(wind_direction_met(0.0, 0.0))

    def test_roundtrip(self):
        s, d = np.array([3.0, 7.5, 12.0]), np.array([10.0, 190.0, 359.0])
        u, v = uv_from_speed_direction(s, d)
        np.testing.assert_allclose(wind_speed(u, v), s)
        np.testing.assert_allclose(wind_direction_met(u, v), d, atol=1e-9)

    def test_density_standard(self):
        # dry air at 101325 Pa, 288.15 K -> 1.225 kg m-3 (ISA) within Rd rounding
        assert air_density(101325, 288.15, 0.0) == pytest.approx(1.225, rel=2e-3)


def synthetic_sigma_coeffs(n=30):
    """SYNTHETIC pure-sigma coefficients (NOT ERA5 L137) for testing the integration algorithm."""
    b = np.linspace(0, 1, n + 1) ** 1.5
    return vr.HybridCoefficients(np.zeros(n + 1), b, source="synthetic-test")


class TestVertical:
    def test_coefficient_validation_rejects_bad(self):
        with pytest.raises(vr.CoefficientError):
            vr.validate_coefficients(np.zeros(5), np.linspace(1, 0, 5), expected_nlev=4)
        with pytest.raises(vr.CoefficientError):
            vr.validate_coefficients(np.zeros(5), np.linspace(0, 1, 5), expected_nlev=137)

    def test_isothermal_hydrostatic(self):
        c = synthetic_sigma_coeffs()
        T, ps, phis = 280.0, 100000.0, 500.0 * G0
        t = np.full((2, c.nlev), T)
        q = np.zeros_like(t)
        phi, pf = vr.geopotential_on_model_levels(t, q, np.array([ps, ps]), np.array([phis, phis]), c)
        ph = c.half_pressure(ps)
        # full-level geopotential must lie between analytic values at its bounding half levels
        lo = phis + R_DRY * T * np.log(ps / ph[1:])
        hi = phis + R_DRY * T * np.log(ps / np.maximum(ph[:-1], 0.1))
        assert np.all(phi[0] >= lo - 1e-6) and np.all(phi[0] <= hi + 1e-6)
        # and agree with analytic at full-level pressure within 1 % of the layer thickness for lower levels
        ana = phis + R_DRY * T * np.log(ps / pf[0])
        np.testing.assert_allclose(phi[0, 5:], ana[5:], rtol=2e-3)
        z = vr.height_agl_from_geopotential(phi, np.array([phis, phis]))
        assert vr.check_heights(z, top_to_bottom=True, max_lowest_m=1e4).n_non_monotonic == 0

    def test_partial_levels_match_full(self):
        c = synthetic_sigma_coeffs()
        rng = np.random.default_rng(0)
        t = 250 + 40 * np.linspace(0, 1, c.nlev)[None, :] + rng.normal(0, 1, (3, c.nlev))
        q = np.full_like(t, 0.005)
        ps, phis = np.full(3, 98000.0), np.full(3, 1000.0)
        full, _ = vr.geopotential_on_model_levels(t, q, ps, phis, c)
        part, _ = vr.geopotential_on_model_levels(t[:, 10:], q[:, 10:], ps, phis, c, levels=np.arange(11, c.nlev + 1))
        np.testing.assert_allclose(part, full[:, 10:])

    def test_partial_levels_must_reach_surface(self):
        c = synthetic_sigma_coeffs()
        with pytest.raises(ValueError):
            vr.geopotential_on_model_levels(np.ones((1, 5)), np.zeros((1, 5)), np.array([1e5]), np.array([0.0]), c, levels=np.arange(1, 6))

    def test_geometric_height(self):
        z = vr.geopotential_to_geometric_height(1000.0 * G0)
        assert 1000.0 < z < 1000.2

    def test_pressure_level_below_ground_masked(self):
        z_pl = np.array([[1000.0, 500.0, 50.0]]) * G0       # 850, 925, 1000 hPa (top->bottom)
        z_agl, below = vr.pressure_level_heights_agl(z_pl, np.array([200.0 * G0]), np.array([97000.0]),
                                                     np.array([85000.0, 92500.0, 100000.0]))
        assert below.tolist() == [[False, False, True]]
        assert np.isnan(z_agl[0, 2]) and z_agl[0, 0] == pytest.approx(800.0, rel=1e-3)


class TestProfiles:
    def test_no_silent_extrapolation(self):
        out, ex = wp.interpolate_profile([10, 100, 1000], [5, 8, 12], [5, 50, 2000])
        assert np.isnan(out[0]) and np.isnan(out[2]) and np.isfinite(out[1]) and not ex.any()
        out, ex = wp.interpolate_profile([10, 100, 1000], [5, 8, 12], [5, 2000], allow_extrapolation=True)
        assert ex.all() and out.tolist() == [5, 12]

    def test_log_interpolation(self):
        out, _ = wp.interpolate_profile([10, 1000], [0, 2], [100])
        assert out[0] == pytest.approx(1.0)

    def test_profiles_to_heights_and_stats(self, synthetic_hourly_profiles):
        fh = wp.profiles_to_heights(synthetic_hourly_profiles.head(7 * 48), [100, 200, 5000])
        wide = wp.to_wide(fh)
        assert wide[5000.0].isna().all()
        summ = wp.profile_summary(wide)
        assert summ.loc[200.0, "mean"] > summ.loc[100.0, "mean"]

    def test_turbulence_refused_for_hourly(self):
        s = pd.Series(np.ones(48), index=pd.date_range("2020", periods=48, freq="h"))
        res, msg = wp.turbulence_intensity(s)
        assert res is None and "unavailable" in msg

    def test_persistence_breaks_on_gaps(self):
        idx = pd.date_range("2020-01-01", periods=10, freq="h").delete([5])
        s = pd.Series(10.0, index=idx)
        runs = wp.persistence(s, 5.0, expected_step="1h")
        assert sorted(runs.tolist()) == [4.0, 5.0]

    def test_wind_rose_sums_to_one(self):
        rng = np.random.default_rng(0)
        tab = wp.wind_rose(rng.uniform(0, 20, 1000), rng.uniform(0, 360, 1000))
        assert tab.to_numpy().sum() == pytest.approx(1.0)


class TestShearVeer:
    def test_power_law_recovers_exponent(self):
        z = np.array([10, 50, 100, 200, 400.0])
        s = 5 * (z / 10) ** 0.2
        assert shear.fit_power_law(z, s)["alpha"] == pytest.approx(0.2)
        assert shear.power_law_exponent(s[0], s[2], z[0], z[2]) == pytest.approx(0.2)

    def test_log_law_recovers_z0(self):
        z = np.array([10, 20, 40, 80.0])
        s = (0.4 / 0.4) * np.log(z / 0.05)
        r = shear.fit_log_law(z, s)
        assert r["z0"] == pytest.approx(0.05, rel=1e-6) and r["u_star"] == pytest.approx(0.4)

    def test_veer_wraps(self):
        assert veer.veer_between(350, 10) == pytest.approx(20)
        assert veer.veer_between(10, 350) == pytest.approx(-20)
