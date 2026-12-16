"""Wind speed / direction and air density.

Direction convention (meteorological, documented everywhere in the platform):
    direction = the compass bearing the wind blows FROM, in degrees clockwise from true north,
    in [0, 360). A westerly wind (u > 0, v = 0) has direction 270 deg; a southerly (u = 0, v > 0) 180 deg.
    Calm (speed == 0) has undefined direction -> NaN.
This is NOT the mathematical vector angle atan2(v, u) measured anticlockwise from +x.
"""
from __future__ import annotations

import numpy as np

from awe_atlas.utils.units import EPS_VIRTUAL, R_DRY


def wind_speed(u, v):
    """Horizontal wind speed sqrt(u^2 + v^2) [m s-1]."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return np.hypot(u, v)


def wind_direction_met(u, v, calm_threshold: float = 0.0):
    """Meteorological direction (from), degrees in [0, 360). NaN where speed <= calm_threshold."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    d = np.degrees(np.arctan2(-u, -v)) % 360.0
    d = np.where(np.isclose(d, 360.0), 0.0, d)
    spd = np.hypot(u, v)
    return np.where(spd > calm_threshold, d, np.nan)


def uv_from_speed_direction(speed, direction_deg):
    """Inverse of the meteorological convention: returns (u, v) in m s-1."""
    s = np.asarray(speed, dtype=float)
    d = np.radians(np.asarray(direction_deg, dtype=float))
    return -s * np.sin(d), -s * np.cos(d)


def virtual_temperature(t_k, q):
    return np.asarray(t_k, dtype=float) * (1.0 + EPS_VIRTUAL * np.asarray(q, dtype=float))


def air_density(pressure_pa, t_k, q=0.0):
    """Moist-air density rho = p / (Rd Tv) [kg m-3]."""
    return np.asarray(pressure_pa, dtype=float) / (R_DRY * virtual_temperature(t_k, q))


def wind_power_density(rho, speed):
    """Kinetic power flux through unit area, 0.5 rho V^3 [W m-2].

    This is the ATMOSPHERIC RESOURCE metric. It is not extractable power and not AWE output.
    """
    return 0.5 * np.asarray(rho, dtype=float) * np.asarray(speed, dtype=float) ** 3
