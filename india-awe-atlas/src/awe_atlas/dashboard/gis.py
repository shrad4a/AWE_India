"""Protected areas (WDPA / WD-OECM) for the dashboard.

build_protected()  reads the WDPA shapefiles ONCE (needs geopandas + pyogrio) and writes two small GeoJSON files:
    protected_areas.geojson   detailed (about 200 m) polygons with name, designation, IUCN category, status.
                              Used for the point-in-polygon check of the location checker and of every atlas cell.
    protected_display.geojson one dissolved, coarse (about 2 km) shape without tiny polygons. Used for the grey map layer.
Protected class    reads protected_areas.geojson with shapely only (no geopandas needed at run time).

What counts as "protected" here: sites with status Designated, Inscribed, Established or Adopted (WDPA reporting
convention; Proposed and Not Reported are left out), terrestrial and coastal (fully marine sites are left out because the
atlas is an onshore atlas). WD-OECM sites ("other effective area-based conservation measures") are included and
marked as such. This is a screening layer, not a legal siting decision: boundaries are generalised and the database
is only as current as its download date.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

INDIA_BBOX = (67.0, 5.0, 98.5, 38.5)          # lon_min, lat_min, lon_max, lat_max (read window for the shapefiles)
KEEP_STATUS = ("designated", "inscribed", "established", "adopted")

_NAME = ("NAME_ENG", "NAME", "ORIG_NAME")
_DESIG = ("DESIG_ENG", "DESIG")
_OTHER = {"iucn": ("IUCN_CAT",), "status": ("STATUS",), "iso3": ("ISO3",), "marine": ("MARINE",), "site_type": ("SITE_TYPE", "DESIG_TYPE")}


def _pick(cols, options):
    low = {c.lower(): c for c in cols}
    for o in options:
        if o.lower() in low:
            return low[o.lower()]
    return None


def polygon_files(wdpa_dir) -> list[Path]:
    return sorted(Path(wdpa_dir).rglob("*polygons.shp"))


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def _read_part(shp: Path, bbox, verbose: bool):
    import pyogrio
    fields = list(pyogrio.read_info(shp)["fields"])
    cols = {"name": _pick(fields, _NAME), "desig": _pick(fields, _DESIG)}
    cols.update({k: _pick(fields, v) for k, v in _OTHER.items()})
    use = [c for c in cols.values() if c]
    gdf = pyogrio.read_dataframe(shp, bbox=bbox, columns=use)
    if verbose:
        print(f"  {shp.parent.name}: {len(gdf)} polygons inside the India window; columns used: "
              + ", ".join(f"{k}={v}" for k, v in cols.items() if v))
    out = gdf[["geometry"]].copy()
    for k, c in cols.items():
        out[k] = gdf[c].astype(str).str.strip() if c else ""
    return out


def build_protected(wdpa_dir, out_dir, bbox=INDIA_BBOX, detail_tol=0.002, display_tol=0.02, min_display_deg2=0.0004,
                    verbose=True) -> dict:
    """Read the WDPA polygon shapefiles, keep protected sites in India, write the two GeoJSON files. Returns counts."""
    import geopandas as gpd
    import pandas as pd
    import pyogrio
    import shapely

    files = polygon_files(wdpa_dir)
    if not files:
        raise FileNotFoundError(f"no *polygons.shp found under {wdpa_dir}")
    if verbose:
        print(f"[gis] reading {len(files)} WDPA polygon file(s) (this takes a few minutes the first time)")
    parts = [_read_part(f, bbox, verbose) for f in files]
    gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs="EPSG:4326")
    n_all = len(gdf)
    if (gdf["iso3"] != "").any() and gdf["iso3"].str.contains("IND").any():
        gdf = gdf[gdf["iso3"].str.contains("IND")]
    n_india = len(gdf)
    if (gdf["status"] != "").any():
        gdf = gdf[gdf["status"].str.lower().isin(KEEP_STATUS)]
    n_status = len(gdf)
    if (gdf["marine"] != "").any():
        gdf = gdf[gdf["marine"].str.strip().str[:1] != "2"]
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf["geometry"] = shapely.make_valid(gdf.geometry.values)
    gdf["geometry"] = gdf.geometry.simplify(detail_tol, preserve_topology=True)
    gdf = gdf[~gdf.geometry.is_empty].reset_index(drop=True)
    gdf["oecm"] = gdf["site_type"].str.upper().str.contains("OECM") | gdf["desig"].str.upper().str.contains("OECM")
    keep = ["name", "desig", "iucn", "status", "oecm", "geometry"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pyogrio.write_dataframe(gdf[keep], out_dir / "protected_areas.geojson", driver="GeoJSON", COORDINATE_PRECISION=4)
    # coarse single shape for the map: drop tiny polygons, dissolve, simplify
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # the area is deliberately in square degrees: a size filter only, not a measurement
        big = gdf[gdf.geometry.area >= min_display_deg2]
    u = big.geometry.union_all() if hasattr(big.geometry, "union_all") else big.geometry.unary_union
    u = shapely.make_valid(u).simplify(display_tol, preserve_topology=True)
    d = gpd.GeoDataFrame({"layer": ["protected areas"]}, geometry=[u], crs="EPSG:4326")
    pyogrio.write_dataframe(d, out_dir / "protected_display.geojson", driver="GeoJSON", COORDINATE_PRECISION=3)
    info = {"polygons_read_in_window": int(n_all), "after_country_filter": int(n_india), "after_status_filter": int(n_status),
            "kept": int(len(gdf)), "kept_oecm": int(gdf["oecm"].sum()), "files": [str(f) for f in files],
            "detail_tolerance_deg": detail_tol, "display_tolerance_deg": display_tol,
            "status_kept": list(KEEP_STATUS), "marine_only_dropped": True}
    (out_dir / "protected_info.json").write_text(json.dumps(info, indent=2))
    if verbose:
        sz = {p.name: round(p.stat().st_size / 1e6, 1) for p in out_dir.glob("protected_*.geojson")}
        print(f"[gis] kept {info['kept']} protected sites ({info['kept_oecm']} OECM) of {n_all} read; file sizes MB: {sz}")
    return info


class Protected:
    """Point-in-polygon check against protected_areas.geojson (shapely only)."""

    def __init__(self, geojson_path):
        from shapely.geometry import shape
        from shapely.strtree import STRtree
        d = json.loads(Path(geojson_path).read_text(encoding="utf-8"))
        self.geoms, self.attrs = [], []
        for f in d["features"]:
            if not f.get("geometry"):
                continue
            self.geoms.append(shape(f["geometry"]))
            p = f.get("properties") or {}
            self.attrs.append({"name": p.get("name", ""), "desig": p.get("desig", ""), "iucn": p.get("iucn", ""),
                               "status": p.get("status", ""), "oecm": bool(p.get("oecm", False))})
        self.tree = STRtree(self.geoms)

    def __len__(self):
        return len(self.geoms)

    def at(self, lat: float, lon: float) -> list[dict]:
        """Protected sites that contain (or touch) the point."""
        from shapely.geometry import Point
        idx = self.tree.query(Point(lon, lat), predicate="intersects")
        return [self.attrs[int(i)] for i in sorted(idx)]

    def nearest(self, lat: float, lon: float):
        """(attributes, distance in km) of the closest protected site, or (None, nan) if there are none."""
        from shapely.geometry import Point
        from shapely.ops import nearest_points
        if not self.geoms:
            return None, float("nan")
        pt = Point(lon, lat)
        i = int(self.tree.nearest(pt))
        q = nearest_points(pt, self.geoms[i])[1]
        return self.attrs[i], float(haversine_km(lat, lon, q.y, q.x))

    def flag(self, lat, lon) -> list[dict | None]:
        """For arrays of points: the first containing site (attributes) or None."""
        import shapely
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        out: list[dict | None] = [None] * len(lat)
        if not self.geoms:
            return out
        hit = self.tree.query(shapely.points(lon, lat), predicate="intersects")
        for pi, gi in zip(hit[0], hit[1]):
            if out[int(pi)] is None:
                out[int(pi)] = self.attrs[int(gi)]
        return out


def dist_km(lat1, lon1, lat2, lon2):
    return float(haversine_km(lat1, lon1, lat2, lon2)) if not math.isnan(lat1 + lon1 + lat2 + lon2) else float("nan")
