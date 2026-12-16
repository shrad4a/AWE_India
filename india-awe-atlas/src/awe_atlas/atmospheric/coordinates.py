"""Geographic helpers: validation, distances, grid-cell selection, bilinear weights."""
from __future__ import annotations

import numpy as np

from awe_atlas.utils.units import EARTH_RADIUS_M

INDIA_BBOX = dict(lat_min=6.0, lat_max=37.5, lon_min=68.0, lon_max=97.5)


def validate_lat_lon(lat: float, lon: float) -> None:
    if not (-90.0 <= lat <= 90.0) or not np.isfinite(lat):
        raise ValueError(f"invalid latitude {lat}")
    if not (-180.0 <= lon <= 360.0) or not np.isfinite(lon):
        raise ValueError(f"invalid longitude {lon}")


def in_india_bbox(lat: float, lon: float, bbox=INDIA_BBOX) -> bool:
    """Bounding-box test only — NOT a test of Indian territory. Use admin boundaries for that."""
    return bbox["lat_min"] <= lat <= bbox["lat_max"] and bbox["lon_min"] <= lon <= bbox["lon_max"]


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(lambda x: np.radians(np.asarray(x, dtype=float)), (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def to_0_360(lon):
    return np.mod(np.asarray(lon, dtype=float), 360.0)


def nearest_index(grid_values, target: float) -> int:
    g = np.asarray(grid_values, dtype=float)
    return int(np.argmin(np.abs(g - target)))


def bilinear_weights(lat_grid, lon_grid, lat: float, lon: float):
    """Indices and weights of the 4 surrounding nodes on a regular grid (any axis ordering).

    Returns list of (i_lat, i_lon, weight). Raises if the point lies outside the grid.
    """
    la = np.asarray(lat_grid, dtype=float)
    lo = np.asarray(lon_grid, dtype=float)

    def bracket(g, x):
        asc = g[-1] > g[0]
        gs = g if asc else g[::-1]
        if x < gs[0] or x > gs[-1]:
            raise ValueError(f"point {x} outside grid [{gs[0]}, {gs[-1]}]")
        j = int(np.clip(np.searchsorted(gs, x) - 1, 0, len(gs) - 2))
        w = (x - gs[j]) / (gs[j + 1] - gs[j])
        if not asc:
            return len(g) - 1 - j, len(g) - 2 - j, w
        return j, j + 1, w

    i0, i1, wy = bracket(la, lat)
    j0, j1, wx = bracket(lo, lon)
    return [(i0, j0, (1 - wy) * (1 - wx)), (i0, j1, (1 - wy) * wx),
            (i1, j0, wy * (1 - wx)), (i1, j1, wy * wx)]


def local_enu(lat, lon, alt, lat0, lon0, alt0):
    """Small-area east/north/up [m] relative to a reference point (equirectangular approximation;
    error < 0.1 % within ~10 km). Use pyproj for larger areas."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    e = np.radians(lon - lon0) * EARTH_RADIUS_M * np.cos(np.radians(lat0))
    n = np.radians(lat - lat0) * EARTH_RADIUS_M
    return e, n, np.asarray(alt, dtype=float) - alt0
