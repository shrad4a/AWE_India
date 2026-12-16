"""WDPA protected-area screening. Overlap or proximity => CONDITIONAL constraint requiring legal review.
A protected-area polygon is NOT automatically treated as a legal prohibition."""
from __future__ import annotations

from awe_atlas.gis.vector import Feature, distance_to_feature_m


def screen(features: list[Feature], lon: float, lat: float, buffer_m: float = 5000.0) -> dict:
    hits = []
    for f in features:
        d = distance_to_feature_m(f, lon, lat)
        if d <= buffer_m:
            p = f.properties
            hits.append({"name": p.get("NAME") or p.get("name"), "designation": p.get("DESIG_ENG") or p.get("DESIG"),
                         "iucn_category": p.get("IUCN_CAT"), "status": p.get("STATUS"), "wdpa_id": p.get("WDPAID"),
                         "distance_m": d, "inside": d == 0.0})
    return {"n_within_buffer": len(hits), "inside_any": any(h["inside"] for h in hits), "buffer_m": buffer_m,
            "hits": sorted(hits, key=lambda h: h["distance_m"]),
            "category": "conditional" if hits else "none",
            "note": "Protected-area overlap requires review of the applicable legal regime; not an automatic exclusion."}
