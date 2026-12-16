"""Physical constants and unit helpers. SI units throughout unless a name says otherwise."""
from __future__ import annotations

import numpy as np

G0 = 9.80665               # standard gravity [m s-2] (WMO; used by ECMWF to convert geopotential)
R_DRY = 287.06             # gas constant dry air [J kg-1 K-1] (value used in ECMWF IFS documentation)
R_VAP = 461.52             # gas constant water vapour [J kg-1 K-1]
EPS_VIRTUAL = 0.609133    # Tv = T (1 + EPS q); constant used in ECMWF compute_geopotential_on_ml.py
                          # (Rv/Rd - 1 = 0.6078 with the values above; difference in height < 0.05 %)
EARTH_RADIUS_M = 6371229.0  # spherical Earth radius used by ECMWF IFS [m]
P0_STD = 101325.0          # standard sea-level pressure [Pa]

UNITS = {
    "u": "m s-1", "v": "m s-1", "wind_speed": "m s-1", "wind_direction": "degree (meteorological, from)",
    "temperature": "K", "specific_humidity": "kg kg-1", "pressure": "Pa", "height_agl": "m",
    "geopotential": "m2 s-2", "air_density": "kg m-3", "power": "W", "energy": "Wh",
}


def celsius_to_kelvin(t_c):
    return np.asarray(t_c, dtype=float) + 273.15


def kmh_to_ms(v):
    return np.asarray(v, dtype=float) / 3.6


def knots_to_ms(v):
    return np.asarray(v, dtype=float) * 0.514444
