"""AWEbox integration status.

AWEbox (https://github.com/awebox/awebox) is a CasADi-based optimal-control toolbox for AWE trajectory
optimisation. It was NOT installed or exercised in the build environment of v0.1, so this module only
detects it and reports what an integration would require. The platform's energy figures come from the
simplified quasi-steady model in ``pumping_cycle.py`` and must not be described as AWEbox results.

Integration plan (to be executed and documented before any use):
  1. pip install awebox (requires casadi; check current docs for supported Python versions)
  2. reproduce a documented AWEbox example for a ground-generation (lift-mode) single-kite system
  3. map configuration parameters (wing geometry, aero model, tether) to AWEbox options
  4. compare AWEbox optimal cycle power with this platform's quasi-steady estimate at matched wind
  5. record versions, options and any parameter that could not be mapped
"""
from __future__ import annotations

import importlib.util


def status() -> dict:
    found = importlib.util.find_spec("awebox") is not None
    casadi = importlib.util.find_spec("casadi") is not None
    return {"awebox_installed": found, "casadi_installed": casadi,
            "integration_implemented": False,
            "message": ("AWEbox detected but no validated integration exists in v0.1." if found else
                        "AWEbox not installed; integration not implemented. Energy estimates use the documented "
                        "quasi-steady pumping-cycle model.")}
