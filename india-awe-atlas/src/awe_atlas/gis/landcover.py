"""ESA WorldCover 2021 v200 (10 m) land-cover sampling.

Class codes (ESA WorldCover product user manual): 10 Tree cover, 20 Shrubland, 30 Grassland,
40 Cropland, 50 Built-up, 60 Bare / sparse vegetation, 70 Snow and ice, 80 Permanent water bodies,
90 Herbaceous wetland, 95 Mangroves, 100 Moss and lichen.
"""
from __future__ import annotations

import numpy as np

WORLDCOVER_CLASSES = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up",
                      60: "Bare / sparse vegetation", 70: "Snow and ice", 80: "Permanent water bodies",
                      90: "Herbaceous wetland", 95: "Mangroves", 100: "Moss and lichen"}

# Screening role of each class for ONSHORE ground stations. These are screening defaults, editable in
# the UI; none is a legal determination.
DEFAULT_ROLE = {50: "conditional", 80: "physical_exclusion_onshore", 90: "conditional", 95: "conditional",
                70: "conditional", 10: "conditional"}


def class_fractions(arr: np.ndarray) -> dict:
    a = np.asarray(arr).ravel()
    a = a[np.isin(a, list(WORLDCOVER_CLASSES))]
    if a.size == 0:
        return {}
    vals, cnt = np.unique(a, return_counts=True)
    return {WORLDCOVER_CLASSES[int(v)]: float(c / a.size) for v, c in zip(vals, cnt)}


def sample_worldcover(path: str, lat: float, lon: float, radius_px: int = 50) -> dict:
    try:
        import rasterio
    except ImportError as e:
        raise ImportError("land-cover sampling requires rasterio") from e
    with rasterio.open(path) as src:
        r, c = src.index(lon, lat)
        win = rasterio.windows.Window(c - radius_px, r - radius_px, 2 * radius_px + 1, 2 * radius_px + 1)
        arr = src.read(1, window=win, boundless=True, fill_value=0)
    centre = int(arr[radius_px, radius_px])
    return {"class_code": centre, "class_name": WORLDCOVER_CLASSES.get(centre, "no data"),
            "fractions_in_window": class_fractions(arr), "window_radius_m": radius_px * 10.0,
            "screening_role": DEFAULT_ROLE.get(centre, "indicator"), "product": "ESA WorldCover 2021 v200",
            "source_file": str(path)}
