"""Basic aerodynamic relations. Necessary, but NOT a complete AWE energy model.

q = 0.5 rho V^2 ;  L = q S CL ;  D = q S CD ;  R = q S sqrt(CL^2 + CD^2)
Tether drag is lumped into an effective kite drag coefficient (Houska & Diehl 2007; Argatov et al. 2009):
    CD_eff = CD + CD_tether * d * L_tether / (4 S)
which assumes a straight tether whose apparent velocity grows linearly from 0 at the ground station
to the kite value.
"""
from __future__ import annotations

import numpy as np


def dynamic_pressure(rho, v):
    return 0.5 * np.asarray(rho, dtype=float) * np.asarray(v, dtype=float) ** 2


def lift(rho, v, area, cl):
    return dynamic_pressure(rho, v) * area * cl


def drag(rho, v, area, cd):
    return dynamic_pressure(rho, v) * area * cd


def resultant_force(rho, v, area, cl, cd):
    return dynamic_pressure(rho, v) * area * np.hypot(cl, cd)


def effective_drag_coefficient(cd_kite, cd_tether, tether_diameter, tether_length, area):
    return cd_kite + cd_tether * tether_diameter * tether_length / (4.0 * area)


def loyd_crosswind_power_upper_bound(rho, v_w, area, cl, cd):
    """Loyd (1980) optimum crosswind traction power (reel-out factor 1/3, beta = 0, massless):
    P = (4/27) * 0.5 rho v^3 S CL (CL/CD)^2.  An idealised theoretical bound, NOT an AWE system output."""
    return (4.0 / 27.0) * 0.5 * np.asarray(rho) * np.asarray(v_w) ** 3 * area * cl * (cl / cd) ** 2
