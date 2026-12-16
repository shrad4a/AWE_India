"""Airspace SCREENING from manually imported, documented layers. NOT official aviation clearance.

No reliable public machine-readable feed of Indian airspace structures was identified for v0.1, so
layers are imported manually (GeoJSON/GPKG digitised from AAI eAIP ENR sections, AIP supplements,
NOTAMs, AICs or DGCA material) with a metadata record:
  document_reference, document_date, effective_from, valid_until, upper/lower limits, verification_status
  (verified | unverified | outdated), imported_by, notes.
Absence of a restriction in these layers NEVER implies permission.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from awe_atlas.gis.vector import distance_to_feature_m, read_features

DISCLAIMER = ("Airspace screening only. This is not an aviation clearance or permission. Consult AAI/DGCA "
              "and current AIP, AIP supplements and NOTAMs; absence of a restriction in these layers does not "
              "imply that operation is permitted.")


@dataclass
class AirspaceLayerMeta:
    layer_name: str
    document_reference: str
    document_date: str
    effective_from: str | None = None
    valid_until: str | None = None
    verification_status: str = "unverified"   # verified | unverified | outdated
    imported_by: str = ""
    notes: str = ""


def save_layer_meta(layer_path: Path, meta: AirspaceLayerMeta) -> Path:
    if meta.verification_status not in ("verified", "unverified", "outdated"):
        raise ValueError("verification_status must be verified, unverified or outdated")
    if not meta.document_reference or not meta.document_date:
        raise ValueError("document_reference and document_date are mandatory")
    p = Path(str(layer_path) + ".meta.json")
    p.write_text(json.dumps(asdict(meta), indent=2))
    return p


def load_layer_meta(layer_path: Path) -> AirspaceLayerMeta | None:
    p = Path(str(layer_path) + ".meta.json")
    return AirspaceLayerMeta(**json.loads(p.read_text())) if p.exists() else None


def effective_status(meta: AirspaceLayerMeta | None, today: dt.date | None = None) -> str:
    if meta is None:
        return "unverified (no metadata)"
    today = today or dt.date.today()
    if meta.valid_until and dt.date.fromisoformat(meta.valid_until) < today:
        return "outdated"
    return meta.verification_status


def screen(layer_paths: list[Path], lon: float, lat: float, buffer_m: float = 5000.0) -> dict:
    results = []
    for lp in layer_paths:
        meta = load_layer_meta(lp)
        status = effective_status(meta)
        for f in read_features(lp):
            d = distance_to_feature_m(f, lon, lat)
            if d <= buffer_m:
                results.append({"layer": Path(lp).name, "feature": f.properties.get("name") or f.properties.get("NAME"),
                                "type": f.properties.get("type"), "lower": f.properties.get("lower"),
                                "upper": f.properties.get("upper"), "distance_m": d, "inside": d == 0.0,
                                "layer_status": status, "document": meta.document_reference if meta else None})
    return {"layers_checked": [Path(p).name for p in layer_paths], "hits": results,
            "category": "conditional" if results else ("not_assessed" if not layer_paths else "no_hit_in_imported_layers"),
            "disclaimer": DISCLAIMER}
