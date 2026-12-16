"""India's outline for the dashboard: clips the atlas to India and draws the border on the map.

Source: Natural Earth "Admin 0 - Countries, India point of view" (ne_10m_admin_0_countries_ind). It draws India's boundary as India's
own law and maps define it, which is the right outline for an Indian atlas. build_boundary() looks for the file in data/gis first, then
downloads it (the PC needs internet only this once) and writes data/gis/india_boundary.geojson.

What the clip keeps: grid cells whose centre lies inside the mainland polygons (plus a small coastal margin, because a 0.25 degree
cell on the coast is half land). Islands (Andaman & Nicobar, Lakshadweep) are NOT evaluated: a 0.25 degree reanalysis grid cannot
represent them, and a cell there would be mostly sea.
"""
from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

URLS = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries_ind.geojson",   # GitHub mirror, 13 MB
        "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries_ind.zip",
        "https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_0_countries_ind.zip",
        "https://www.naturalearthdata.com/http//www.naturalearthdata.com/download/10m/cultural/ne_10m_admin_0_countries_ind.zip")
NAME_HINT = "countries_ind"
COAST_MARGIN_DEG = 0.1          # a cell centre this close outside the coast still counts (cells straddle the coastline)
MIN_MAINLAND_DEG2 = 2.0         # polygons smaller than this (islands) are not evaluated
EXPECT_MAX_LAT = 36.0           # India's own boundary reaches about 37 N; a file that stops near 35.5 N is the de facto version
_cache: dict = {}


def find_local(gis_dir) -> Path | None:
    """A Natural Earth India file the user already put under data/gis (zip or shapefile)."""
    gis_dir = Path(gis_dir)
    for pat in (f"*{NAME_HINT}*.zip", f"**/*{NAME_HINT}*.shp", f"*{NAME_HINT}*.geojson"):
        hits = sorted(gis_dir.glob(pat))
        if hits:
            return hits[0]
    return None


def _download(dst_dir: Path, verbose=True) -> Path:
    """Try each mirror; a .geojson or a .zip is saved under data/gis with its own name."""
    import requests
    errs = []
    for url in URLS:
        try:
            r = requests.get(url, timeout=120, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            zipped = url.endswith(".zip")
            if zipped and r.content[:2] != b"PK":
                raise ValueError("not a zip file")
            if not zipped and r.content.lstrip()[:1] != b"{":
                raise ValueError("not a GeoJSON file")
            dst = Path(dst_dir) / f"ne_10m_admin_0_countries_ind{'.zip' if zipped else '.geojson'}"
            dst.write_bytes(r.content)
            if verbose:
                print(f"[boundary] downloaded {len(r.content) / 1e6:.1f} MB from {url}")
            return dst
        except Exception as e:      # try the next mirror
            errs.append(f"{url}: {type(e).__name__}: {e}")
    raise RuntimeError("could not download the India outline:\n  " + "\n  ".join(errs))


def _read_india(src: Path):
    import geopandas as gpd
    import shapely
    if src.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp(prefix="ne_ind_"))
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        shp = sorted(tmp.rglob("*.shp"))
        if not shp:
            raise FileNotFoundError(f"no .shp inside {src}")
        src = shp[0]
    gdf = gpd.read_file(src)
    cols = {c.upper(): c for c in gdf.columns}
    sel = np.zeros(len(gdf), bool)
    for key in ("ADM0_A3", "SOV_A3", "ISO_A3", "GU_A3"):
        if key in cols:
            sel |= (gdf[cols[key]].astype(str) == "IND").to_numpy()
    for key in ("ADMIN", "NAME", "NAME_EN"):
        if key in cols:
            sel |= (gdf[cols[key]].astype(str) == "India").to_numpy()
    if not sel.any():
        raise ValueError(f"no India feature found in {src}; columns: {list(gdf.columns)[:25]}")
    geoms = gdf.loc[sel, "geometry"].values
    return shapely.make_valid(shapely.union_all(geoms))


def build_boundary(out_path, gis_dir=None, simplify_deg=0.005, verbose=True) -> dict:
    """Make data/gis/india_boundary.geojson (a local Natural Earth file if present, else a download)."""
    import shapely
    out_path = Path(out_path)
    gis_dir = Path(gis_dir) if gis_dir else out_path.parent
    gis_dir.mkdir(parents=True, exist_ok=True)
    src = find_local(gis_dir)
    if src is None:
        src = _download(gis_dir, verbose)
    elif verbose:
        print(f"[boundary] using {src}")
    u = shapely.simplify(_read_india(src), simplify_deg, preserve_topology=True)
    minx, miny, maxx, maxy = u.bounds
    warn = ""
    if maxy < EXPECT_MAX_LAT:
        warn = (f"the outline stops at {maxy:.1f} N, so it is not the India point-of-view file; "
                "use ne_10m_admin_0_countries_ind from naturalearthdata.com")
        print("[boundary] WARNING:", warn)
    out_path.write_text(json.dumps({"type": "Feature", "properties": {"name": "India", "source": "Natural Earth admin-0 India point of view"},
                                    "geometry": json.loads(shapely.to_geojson(u))}), encoding="utf-8")
    _cache.clear()
    info = {"file": str(out_path), "bounds": [round(v, 2) for v in (minx, miny, maxx, maxy)], "warning": warn}
    if verbose:
        print(f"[boundary] wrote {out_path} (extent {info['bounds']})")
    return info


def ensure_boundary(out_path, verbose=True) -> bool:
    """True when the boundary file exists afterwards. Never raises: prints what to do by hand when the download is not possible."""
    out_path = Path(out_path)
    if out_path.exists():
        return True
    try:
        build_boundary(out_path, verbose=verbose)
        return True
    except Exception as e:
        print(f"[boundary] could not build the India outline automatically: {type(e).__name__}: {e}\n"
              f"  Download ne_10m_admin_0_countries_ind.zip (or .geojson) from https://www.naturalearthdata.com (Admin 0 - Countries point-of-views),\n"
              f"  put it in {out_path.parent} and run:  python scripts/awe_cli.py india-boundary")
        return False


def load_union(path):
    """The outline as one shapely geometry (cached per file version)."""
    import shapely
    from shapely.geometry import shape
    p = Path(path)
    key = (str(p), p.stat().st_mtime)
    if key not in _cache:
        d = json.loads(p.read_text(encoding="utf-8"))
        geoms = [shape(f["geometry"]) for f in d["features"]] if d.get("type") == "FeatureCollection" else [shape(d.get("geometry", d))]
        _cache.clear()
        _cache[key] = shapely.union_all(geoms)
    return _cache[key]


def _mainland(u, min_area=MIN_MAINLAND_DEG2):
    import shapely
    parts = [g for g in getattr(u, "geoms", [u]) if g.area >= min_area]
    return shapely.union_all(parts) if parts else u


def inside_mask(lat, lon, path, margin_deg=COAST_MARGIN_DEG, min_area_deg2=MIN_MAINLAND_DEG2) -> np.ndarray:
    """True where a cell centre lies inside mainland India (with the coastal margin)."""
    import shapely
    g = _mainland(load_union(path), min_area_deg2).buffer(margin_deg)
    shapely.prepare(g)
    return np.asarray(shapely.contains_xy(g, np.asarray(lon, float), np.asarray(lat, float)), bool)


def outline_xy(path):
    """Longitudes and latitudes of every ring of the outline, separated by None, ready for a Plotly line trace."""
    u = load_union(path)
    xs, ys = [], []
    for g in getattr(u, "geoms", [u]):
        if g.geom_type != "Polygon":
            continue
        x, y = g.exterior.xy
        xs += list(x) + [None]
        ys += list(y) + [None]
    return xs, ys
