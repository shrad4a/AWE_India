"""Terrain from Copernicus DEM GLO-30/GLO-90.

IMPORTANT: Copernicus DEM is a Digital SURFACE Model (includes buildings, vegetation canopy). It is
labelled 'surface elevation (DSM)' everywhere and never called bare-earth terrain.
Slope uses Horn's (1981) 3x3 method on a local metric grid spacing.
"""
from __future__ import annotations

import numpy as np

from awe_atlas.utils.units import EARTH_RADIUS_M

PRODUCT_NOTE = "Copernicus DEM (DSM: surface elevation incl. buildings/vegetation; not bare-earth)"


def horn_slope_deg(window: np.ndarray, dx_m: float, dy_m: float) -> float:
    z = np.asarray(window, dtype=float)
    if z.shape != (3, 3) or not np.isfinite(z).all():
        return np.nan
    dzdx = ((z[0, 2] + 2 * z[1, 2] + z[2, 2]) - (z[0, 0] + 2 * z[1, 0] + z[2, 0])) / (8 * dx_m)
    dzdy = ((z[2, 0] + 2 * z[2, 1] + z[2, 2]) - (z[0, 0] + 2 * z[0, 1] + z[0, 2])) / (8 * dy_m)
    return float(np.degrees(np.arctan(np.hypot(dzdx, dzdy))))


def sample_dem(path: str, lat: float, lon: float, context_radius_px: int = 15) -> dict:
    try:
        import rasterio
    except ImportError as e:
        raise ImportError("terrain sampling requires rasterio") from e
    with rasterio.open(path) as src:
        if src.crs and src.crs.to_epsg() != 4326:
            raise ValueError("expected a geographic (EPSG:4326) DEM tile; reproject first")
        r, c = src.index(lon, lat)
        win = rasterio.windows.Window(c - context_radius_px, r - context_radius_px, 2 * context_radius_px + 1, 2 * context_radius_px + 1)
        arr = src.read(1, window=win, boundless=True, fill_value=np.nan).astype(float)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        resx, resy = src.res
    dy = np.radians(resy) * EARTH_RADIUS_M
    dx = np.radians(resx) * EARTH_RADIUS_M * np.cos(np.radians(lat))
    k = context_radius_px
    centre = arr[k, k]
    return {"surface_elevation_m": float(centre), "slope_deg": horn_slope_deg(arr[k - 1:k + 2, k - 1:k + 2], dx, dy),
            "local_relief_m": float(np.nanmax(arr) - np.nanmin(arr)),
            "context_radius_m": float(k * max(dx, dy)), "product": PRODUCT_NOTE, "source_file": str(path)}
