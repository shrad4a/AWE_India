"""Distance to electricity infrastructure. Proximity is NOT evidence of connection capacity.
Each layer carries a provenance label: 'CEA (official)' or 'OpenStreetMap (preliminary reference)'."""
from __future__ import annotations

from awe_atlas.gis.vector import Feature, nearest


def screen(lines: list[Feature], substations: list[Feature], lon: float, lat: float, source_label: str) -> dict:
    fl, dl = nearest(lines, lon, lat)
    fs, ds = nearest(substations, lon, lat)
    return {"distance_to_line_m": dl if lines else None, "nearest_line": (fl.properties if fl else None),
            "distance_to_substation_m": ds if substations else None, "nearest_substation": (fs.properties if fs else None),
            "source": source_label, "category": "indicator",
            "note": "Distance to infrastructure is a suitability indicator only; grid connection capacity and "
                    "permission are not assessed."}
