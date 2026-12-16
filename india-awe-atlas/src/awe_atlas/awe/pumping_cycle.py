"""Simplified quasi-steady pumping-cycle model (ground-generation, soft or rigid wing).

MODEL (documented in docs/methodology.md, 'AWE cycle model'):
Massless kite and straight tether, steady flight states, kite at azimuth phi = 0 (downwind plane).
For any steady state the tether force is (Schmehl, Noom & van der Vlugt 2013, 'Traction power
generation with tethered wings', in Airborne Wind Energy, Springer, Eq. for the massless case):

    F = 0.5 rho S C_R (1 + E^2) (cos(beta) - f)^2 v_w^2 ,     f = v_reel / v_w,
    C_R = sqrt(CL^2 + CD_eff^2),  E = CL / CD_eff,  CD_eff includes lumped tether drag.

Reel-out (traction): f_o = v_o / v_w > 0, powered aerodynamics (CL_out, CD_out), elevation beta_o.
Reel-in (retraction): f_i = -v_i / v_w < 0, depowered aerodynamics (CL_in, CD_in), elevation beta_i.
Both phases cover the same tether-length interval dL = L_max - L_min:
    t_o = dL / v_o,  t_i = dL / v_i
    E_mech,out = F_o dL ,  E_mech,in = F_i dL
    E_el,net   = eta_gen F_o dL - F_i dL / eta_motor          (net cycle electrical energy)
    P_cycle    = E_el,net / (t_o + t_i)                       (average cycle electrical power)
Operational limits applied: F_o is held at F_max by depowering when the powered force would exceed
it (force-limited regime); configurations with F_i > F_max, v_o > v_o,max, v_i > v_i,max or reel-out
electrical power eta_gen F_o v_o > P_rated are infeasible. Reeling speeds (v_o, v_i) are chosen per
wind speed by grid search to maximise P_cycle.

NEGLECTED (all bias the estimate; magnitudes are not quantified by this model): gravity and inertia of
kite and tether, tether sag, transition phases, turning manoeuvres (phi != 0), wind variation along
the flight path, launch/landing energy, control-system consumption, and storage losses.
The output is MODELLED CYCLE ENERGY, not a validated system simulation and not measured generation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from awe_atlas.awe.aerodynamics import effective_drag_coefficient
from awe_atlas.awe.configurations import AWEConfiguration


class IncompleteConfiguration(ValueError):
    pass


@dataclass
class CycleParams:
    S: float
    cl_o: float
    cd_o: float
    cl_i: float
    cd_i: float
    beta_o: float  # rad
    beta_i: float  # rad
    d_t: float
    cd_t: float
    L_min: float
    L_max: float
    F_max: float
    vo_max: float
    vi_max: float
    eta_g: float
    eta_m: float
    P_rated: float
    v_cut_in: float
    v_cut_out: float

    @classmethod
    def from_config(cls, cfg: AWEConfiguration, operating_altitude_m: float | None = None, **overrides):
        miss = cfg.missing_required()
        if miss:
            raise IncompleteConfiguration(f"configuration '{cfg.id}' has unknown required parameters: {miss}")
        v = {**cfg.values(), **overrides}
        L_min, L_max = float(v["tether_length_min_m"]), float(v["tether_length_max_m"])
        beta_o = np.radians(float(v["elevation_angle_out_deg"]))
        if operating_altitude_m is not None:
            # keep the stroke length, move the tether interval so that the mean kite height = target
            dL = L_max - L_min
            L_mean = operating_altitude_m / np.sin(beta_o)
            L_min, L_max = L_mean - dL / 2, L_mean + dL / 2
            if L_min <= 0:
                raise ValueError("operating altitude too low for the stroke length and elevation angle")
        return cls(S=float(v["projected_area_m2"]), cl_o=float(v["lift_coefficient_out"]), cd_o=float(v["drag_coefficient_out"]),
                   cl_i=float(v["lift_coefficient_in"]), cd_i=float(v["drag_coefficient_in"]), beta_o=beta_o,
                   beta_i=np.radians(float(v["elevation_angle_in_deg"])), d_t=float(v["tether_diameter_m"]),
                   cd_t=float(v["tether_drag_coefficient"]), L_min=L_min, L_max=L_max, F_max=float(v["max_tether_force_N"]),
                   vo_max=float(v["max_reel_out_speed_ms"]), vi_max=float(v["max_reel_in_speed_ms"]),
                   eta_g=float(v["generator_efficiency"]), eta_m=float(v["motor_efficiency"]), P_rated=float(v["rated_power_W"]),
                   v_cut_in=float(v["cut_in_wind_ms"]), v_cut_out=float(v["cut_out_wind_ms"]))

    @property
    def mean_altitude(self) -> float:
        return 0.5 * (self.L_min + self.L_max) * np.sin(self.beta_o)


def tether_force(rho, v_w, f, beta, S, cl, cd_eff):
    cr = np.hypot(cl, cd_eff)
    e2 = (cl / cd_eff) ** 2
    x = np.cos(beta) - f
    return 0.5 * rho * S * cr * (1 + e2) * np.where(x > 0, x, 0.0) ** 2 * v_w ** 2


def cycle_performance(p: CycleParams, v_w, rho, n_grid: int = 60, batch: int = 256) -> dict:
    """Batched wrapper around ``_cycle_core`` (bounded memory). See _cycle_core for outputs."""
    v_w = np.atleast_1d(np.asarray(v_w, dtype=float))
    rho = np.broadcast_to(np.asarray(rho, dtype=float), v_w.shape).ravel()
    shape = v_w.shape
    v_w = v_w.ravel()
    parts = [_cycle_core(p, v_w[i:i + batch], rho[i:i + batch], n_grid) for i in range(0, len(v_w), batch)]
    return {k: np.concatenate([d[k] for d in parts]).reshape(shape) for k in parts[0]}


def _cycle_core(p: CycleParams, v_w, rho, n_grid: int = 60) -> dict:
    """Optimised cycle performance for arrays of wind speed v_w and density rho (same shape).

    Returns dict of arrays: P_cycle_W (net average electrical), E_cycle_J, t_cycle_s, v_o, v_i, F_o, F_i,
    P_out_peak_W (reel-out electrical), regime code (0 not operating, 1 force-unconstrained, 2 force-limited,
    3 power-limited).
    """
    v_w = np.atleast_1d(np.asarray(v_w, dtype=float))
    rho = np.broadcast_to(np.asarray(rho, dtype=float), v_w.shape)
    L_mean = 0.5 * (p.L_min + p.L_max)
    dL = p.L_max - p.L_min
    cdo = effective_drag_coefficient(p.cd_o, p.cd_t, p.d_t, L_mean, p.S)
    cdi = effective_drag_coefficient(p.cd_i, p.cd_t, p.d_t, L_mean, p.S)
    vo = np.linspace(p.vo_max / n_grid, p.vo_max, n_grid)
    vi = np.linspace(p.vi_max / n_grid, p.vi_max, n_grid)

    vw = v_w[:, None]
    rh = rho[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        F_o_free = tether_force(rh, vw, vo[None, :] / np.where(vw > 0, vw, np.nan), p.beta_o, p.S, p.cl_o, cdo)
        F_i = tether_force(rh, vw, -vi[None, :] / np.where(vw > 0, vw, np.nan), p.beta_i, p.S, p.cl_i, cdi)
    F_o = np.minimum(F_o_free, p.F_max)
    P_out_el = p.eta_g * F_o * vo[None, :]
    feas_o = (P_out_el <= p.P_rated * (1 + 1e-9)) & (F_o > 0)
    feas_i = F_i <= p.F_max
    # combine: (n, n_vo, n_vi)
    E_net = (p.eta_g * F_o[:, :, None] - F_i[:, None, :] / p.eta_m) * dL
    t_cyc = dL / vo[None, :, None] + dL / vi[None, None, :]
    P = E_net / t_cyc
    feas = feas_o[:, :, None] & feas_i[:, None, :]
    P = np.where(feas, P, -np.inf)
    flat = P.reshape(len(v_w), -1)
    k = np.nanargmax(np.where(np.isfinite(flat), flat, -np.inf), axis=1)
    io, ii = np.unravel_index(k, (n_grid, n_grid))
    rows = np.arange(len(v_w))
    best = flat[rows, k]
    operating = np.isfinite(best) & (best > 0) & (v_w >= p.v_cut_in) & (v_w <= p.v_cut_out)
    Pc = np.where(operating, best, 0.0)
    Fo_b, Fi_b = F_o[rows, io], F_i[rows, ii]
    regime = np.where(~operating, 0, np.where(P_out_el[rows, io] >= p.P_rated * 0.999, 3,
                                              np.where(F_o_free[rows, io] > p.F_max, 2, 1)))
    tc = dL / vo[io] + dL / vi[ii]
    return dict(P_cycle_W=Pc, E_cycle_J=np.where(operating, best * tc, 0.0), t_cycle_s=np.where(operating, tc, np.nan),
                v_o=np.where(operating, vo[io], np.nan), v_i=np.where(operating, vi[ii], np.nan),
                F_o=np.where(operating, Fo_b, np.nan), F_i=np.where(operating, Fi_b, np.nan),
                P_out_peak_W=np.where(operating, P_out_el[rows, io], 0.0),
                E_out_mech_J=np.where(operating, Fo_b * dL, 0.0), E_in_mech_J=np.where(operating, Fi_b * dL, 0.0),
                regime=regime)


def power_table(p: CycleParams, wind_grid, density_grid, n_grid: int = 60) -> dict:
    """Net average cycle electrical power P[density, wind] [W] for table interpolation."""
    W, R = np.meshgrid(np.asarray(wind_grid, float), np.asarray(density_grid, float))
    res = cycle_performance(p, W.ravel(), R.ravel(), n_grid=n_grid)
    return {"wind_ms": np.asarray(wind_grid, float), "density_kgm3": np.asarray(density_grid, float),
            "P_cycle_W": res["P_cycle_W"].reshape(W.shape), "regime": res["regime"].reshape(W.shape)}


def interpolate_power(table: dict, v_w, rho):
    """Bilinear interpolation in (density, wind). Outside the grid -> NaN (never extrapolated)."""
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((table["density_kgm3"], table["wind_ms"]), table["P_cycle_W"],
                                bounds_error=False, fill_value=np.nan)
    v = np.asarray(v_w, float)
    r = np.asarray(rho, float)
    return f(np.stack([np.broadcast_to(r, v.shape).ravel(), v.ravel()], axis=-1)).reshape(v.shape)
