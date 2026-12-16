"""Wind veer: change of meteorological wind direction with height, using circular differences.

Positive veer = clockwise turning with height (veering); negative = backing. Differences are wrapped
to [-180, 180) — never ordinary subtraction of directions.
"""
from __future__ import annotations

import numpy as np

from awe_atlas.validation.circular_statistics import wrap_deg


def veer_between(dir_lower, dir_upper):
    """Directional change from lower to upper level [deg], wrapped to [-180, 180)."""
    return wrap_deg(np.asarray(dir_upper, dtype=float) - np.asarray(dir_lower, dtype=float))


def veer_rate(direction, z):
    """Veer per metre between adjacent levels (..., nlev) bottom->top [deg m-1] and layer mid-heights."""
    d = np.asarray(direction, dtype=float)
    z = np.asarray(z, dtype=float)
    dd = wrap_deg(np.diff(d, axis=-1))
    dz = np.diff(z, axis=-1)
    return dd / np.where(dz == 0, np.nan, dz), 0.5 * (z[..., 1:] + z[..., :-1])


def veer_from_uv(u_lower, v_lower, u_upper, v_upper):
    """Veer computed from vector components (robust; avoids direction ambiguity in light winds)."""
    a_l = np.arctan2(-np.asarray(u_lower), -np.asarray(v_lower))
    a_u = np.arctan2(-np.asarray(u_upper), -np.asarray(v_upper))
    return wrap_deg(np.degrees(a_u - a_l))
