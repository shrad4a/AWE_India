"""Minimal vector-layer support usable without GeoPandas (GeoJSON), with GeoPandas when available
(GeoPackage, Shapefile, GeoParquet). Coordinates are WGS84 lon/lat."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from awe_atlas.atmospheric.coordinates import local_enu


@dataclass
class Feature:
    geom_type: str
    coords: list            # GeoJSON-style nested coordinates
    properties: dict = field(default_factory=dict)


def read_features(path: str | Path) -> list[Feature]:
    path = Path(path)
    if path.suffix.lower() in (".geojson", ".json"):
        doc = json.loads(path.read_text())
        feats = doc["features"] if doc.get("type") == "FeatureCollection" else [doc]
        return [Feature(f["geometry"]["type"], f["geometry"]["coordinates"], f.get("properties") or {})
                for f in feats if f.get("geometry")]
    try:
        import geopandas as gpd
    except ImportError as e:
        raise ImportError(f"reading {path.suffix} requires geopandas; or convert the layer to GeoJSON") from e
    gdf = gpd.read_file(path) if path.suffix.lower() != ".parquet" else gpd.read_parquet(path)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(4326)
    js = json.loads(gdf.to_json())
    return [Feature(f["geometry"]["type"], f["geometry"]["coordinates"], f.get("properties") or {})
            for f in js["features"] if f.get("geometry")]


def _ring_contains(ring, x, y) -> bool:
    inside = False
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i][:2]
        x2, y2 = ring[(i + 1) % n][:2]
        if (y1 > y) != (y2 > y):
            xin = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < xin:
                inside = not inside
    return inside


def polygon_contains(coords, lon, lat) -> bool:
    """GeoJSON Polygon coordinates: [outer, hole1, ...]."""
    if not _ring_contains(coords[0], lon, lat):
        return False
    return not any(_ring_contains(h, lon, lat) for h in coords[1:])


def feature_contains(f: Feature, lon: float, lat: float) -> bool:
    if f.geom_type == "Polygon":
        return polygon_contains(f.coords, lon, lat)
    if f.geom_type == "MultiPolygon":
        return any(polygon_contains(p, lon, lat) for p in f.coords)
    return False


def _segments(f: Feature):
    if f.geom_type == "Point":
        yield (f.coords, f.coords)
    elif f.geom_type in ("LineString", "MultiPoint"):
        pts = f.coords
        if f.geom_type == "MultiPoint":
            for p in pts:
                yield (p, p)
        else:
            for a, b in zip(pts[:-1], pts[1:]):
                yield (a, b)
    elif f.geom_type in ("MultiLineString", "Polygon"):
        for line in f.coords:
            for a, b in zip(line[:-1], line[1:]):
                yield (a, b)
    elif f.geom_type == "MultiPolygon":
        for poly in f.coords:
            for line in poly:
                for a, b in zip(line[:-1], line[1:]):
                    yield (a, b)


def distance_to_feature_m(f: Feature, lon: float, lat: float) -> float:
    """Shortest distance [m] from the point to the feature (0 if inside a polygon). Local-plane
    approximation around the query point; adequate for distances up to ~100 km."""
    if feature_contains(f, lon, lat):
        return 0.0
    best = np.inf
    for a, b in _segments(f):
        ax, ay, _ = local_enu(a[1], a[0], 0, lat, lon, 0)
        bx, by, _ = local_enu(b[1], b[0], 0, lat, lon, 0)
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else np.clip(-(ax * dx + ay * dy) / L2, 0, 1)
        best = min(best, float(np.hypot(ax + t * dx, ay + t * dy)))
    return best


def nearest(features: list[Feature], lon: float, lat: float):
    if not features:
        return None, np.inf
    d = [distance_to_feature_m(f, lon, lat) for f in features]
    i = int(np.argmin(d))
    return features[i], d[i]
