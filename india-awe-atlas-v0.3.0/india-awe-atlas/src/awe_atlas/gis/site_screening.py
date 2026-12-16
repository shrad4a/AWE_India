"""Three-tier GIS screening and the feasibility classification.

Tiers (never collapsed into one binary score):
  1. hard_exclusions        verified legal or physical prohibitions only
  2. conditional_constraints locations needing further investigation or permission
  3. suitability_indicators  terrain, grid distance, land cover, etc. (reported, not thresholded unless
                             the user sets explicit thresholds)
Missing layers are listed explicitly; a missing layer is 'not assessed', never 'no constraint'.

Feasibility status (under the selected assumptions):
  'Not suitable under the selected assumptions'  any hard exclusion, or modelled energy <= 0
  'Insufficient data for assessment'             required atmospheric/energy inputs missing, or a
                                                 REQUIRED screening layer not assessed
  'Conditionally suitable'                       any conditional constraint, or energy based on
                                                 assumed parameters, or optional layers missing
  'Potentially suitable'                         otherwise
Lack of data is never interpreted as suitability.
"""
from __future__ import annotations

from dataclasses import dataclass, field

LAYERS = ("terrain", "landcover", "protected_areas", "airspace", "grid", "admin")
STATUSES = ("Potentially suitable", "Conditionally suitable", "Not suitable under the selected assumptions",
            "Insufficient data for assessment")


@dataclass
class ScreeningResult:
    hard_exclusions: list[str] = field(default_factory=list)
    conditional_constraints: list[str] = field(default_factory=list)
    suitability_indicators: dict = field(default_factory=dict)
    not_assessed: list[str] = field(default_factory=list)
    layer_results: dict = field(default_factory=dict)


def combine(layer_results: dict, enabled: dict | None = None, offshore: bool = False,
            slope_conditional_deg: float | None = None) -> ScreeningResult:
    """layer_results: {layer: result dict or None}. enabled: {layer: bool}."""
    enabled = enabled or {k: True for k in LAYERS}
    r = ScreeningResult(layer_results=layer_results)
    for layer in LAYERS:
        if not enabled.get(layer, True):
            continue
        res = layer_results.get(layer)
        if res is None:
            r.not_assessed.append(layer)
            continue
        if layer == "landcover":
            role = res.get("screening_role")
            if role == "physical_exclusion_onshore" and not offshore:
                r.hard_exclusions.append(f"land cover at site is '{res['class_name']}' (physical exclusion for an onshore ground station)")
            elif role == "conditional":
                r.conditional_constraints.append(f"land cover '{res['class_name']}' requires site-specific review")
            r.suitability_indicators["land_cover"] = res.get("class_name")
        elif layer == "protected_areas":
            if res.get("n_within_buffer"):
                names = ", ".join(str(h["name"]) for h in res["hits"][:3])
                r.conditional_constraints.append(f"{res['n_within_buffer']} protected area(s) within {res['buffer_m']:.0f} m ({names})")
        elif layer == "airspace":
            if res.get("hits"):
                r.conditional_constraints.append(f"{len(res['hits'])} airspace feature(s) within screening buffer (layer status: "
                                                 f"{', '.join(sorted({h['layer_status'] for h in res['hits']}))})")
            if res.get("category") == "not_assessed":
                r.not_assessed.append("airspace")
            else:
                r.conditional_constraints.append("aviation permission always required (screening is not clearance)")
        elif layer == "terrain":
            r.suitability_indicators.update(surface_elevation_m=res.get("surface_elevation_m"), slope_deg=res.get("slope_deg"),
                                            local_relief_m=res.get("local_relief_m"))
            if slope_conditional_deg is not None and res.get("slope_deg") is not None and res["slope_deg"] > slope_conditional_deg:
                r.conditional_constraints.append(f"slope {res['slope_deg']:.1f} deg exceeds user threshold {slope_conditional_deg} deg")
        elif layer == "grid":
            r.suitability_indicators.update(distance_to_line_m=res.get("distance_to_line_m"),
                                            distance_to_substation_m=res.get("distance_to_substation_m"),
                                            grid_source=res.get("source"))
        for h in res.get("verified_hard_exclusions", []) if isinstance(res, dict) else []:
            r.hard_exclusions.append(h)
    return r


def classify_feasibility(screen: ScreeningResult, energy_available: bool, mean_power_w: float | None,
                         uses_assumed_parameters: bool, validation_available: bool,
                         required_layers=("landcover", "protected_areas", "airspace")) -> dict:
    reasons = []
    if screen.hard_exclusions:
        return {"status": STATUSES[2], "reasons": screen.hard_exclusions}
    if not energy_available or mean_power_w is None:
        reasons.append("modelled energy not available (missing atmospheric data or incomplete AWE configuration)")
    missing_req = [l for l in required_layers if l in screen.not_assessed]
    if missing_req:
        reasons.append(f"required screening layers not assessed: {missing_req}")
    if reasons:
        return {"status": STATUSES[3], "reasons": reasons}
    if mean_power_w <= 0:
        return {"status": STATUSES[2], "reasons": ["modelled net cycle power is not positive at this site/altitude"]}
    cond = list(screen.conditional_constraints)
    if uses_assumed_parameters:
        cond.append("energy estimate relies on analyst-assumed AWE parameters")
    if not validation_available:
        cond.append("atmospheric data not validated against independent observations for this site")
    opt_missing = [l for l in screen.not_assessed if l not in required_layers]
    if opt_missing:
        cond.append(f"optional layers not assessed: {opt_missing}")
    if cond:
        return {"status": STATUSES[1], "reasons": cond}
    return {"status": STATUSES[0], "reasons": ["no exclusions or conditional constraints in the assessed layers"]}


def composite_score(metrics: dict[str, dict[str, float]], weights: dict[str, float], higher_is_better: dict[str, bool]) -> dict:
    """Transparent weighted sum of min-max normalised metrics across sites.

    score_s = sum_k w_k * n_{s,k} / sum_k w_k,  n = (x - min)/(max - min) (inverted if lower is better).
    Hard constraints are NOT part of the score; individual metrics are returned unchanged.
    """
    sites = list(metrics)
    keys = [k for k in weights if weights[k] > 0]
    norm = {s: {} for s in sites}
    for k in keys:
        vals = [metrics[s].get(k) for s in sites]
        finite = [v for v in vals if v is not None]
        lo, hi = (min(finite), max(finite)) if finite else (0, 0)
        for s, v in zip(sites, vals):
            if v is None:
                norm[s][k] = None
            else:
                n = 0.5 if hi == lo else (v - lo) / (hi - lo)
                norm[s][k] = n if higher_is_better.get(k, True) else 1 - n
    scores = {}
    for s in sites:
        avail = [k for k in keys if norm[s][k] is not None]
        wsum = sum(weights[k] for k in avail)
        scores[s] = None if wsum == 0 else sum(weights[k] * norm[s][k] for k in avail) / wsum
    return {"scores": scores, "normalised": norm, "weights": weights,
            "formula": "score = sum_k w_k * minmax_k(x) / sum_k w_k over available metrics"}


def weight_sensitivity(metrics, weights, higher_is_better, n: int = 500, seed: int = 0) -> dict:
    """Rank frequency under Dirichlet-perturbed weights (concentration proportional to given weights)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    keys = [k for k in weights if weights[k] > 0]
    base = np.array([weights[k] for k in keys], float)
    sites = list(metrics)
    counts = {s: np.zeros(len(sites)) for s in sites}
    for _ in range(n):
        w = rng.dirichlet(base / base.sum() * 20)
        sc = composite_score(metrics, dict(zip(keys, w)), higher_is_better)["scores"]
        order = sorted([s for s in sites if sc[s] is not None], key=lambda s: -sc[s])
        for r, s in enumerate(order):
            counts[s][r] += 1
    return {s: (c / n).tolist() for s, c in counts.items()}
