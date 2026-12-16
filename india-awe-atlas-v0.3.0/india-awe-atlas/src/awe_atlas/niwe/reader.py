"""NIWE India Wind Potential 150 m atlas — the platform's MAIN wind dataset.

Source: National Institute of Wind Energy (MNRE), Open Datasets, "India Wind Potential 150m Map wind atlas
Data" (file 150m_Map_Data_A_to_G.csv / .zip). Per NIWE: 150 m AGL, 500 m grid, meso-micro coupled
modelling; per grid point: mean wind speed, Weibull k and A, mean wind power density, mean temperature,
mean pressure (kPa), mean air density, wind direction, joint frequency distribution.

It is a long-term CLIMATOLOGY (no time series). It is model output, not measurement.

Usage: drop the NIWE file (csv, zip containing csv, or xlsx) into data/raw/niwe/. Column names are
detected automatically; if detection fails, write data/raw/niwe/column_mapping.json, e.g.
  {"lat": "Latitude", "lon": "Longitude", "speed": "WS_150", "k": "K", "A": "A", ...}
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from awe_atlas.utils.configuration import data_dir

FIELDS = {  # canonical -> (unit, header patterns tried in order; matched on normalised header text)
    "lat": ("deg", [r"^lat", r"latitude", r"^y$", r"northing"]),
    "lon": ("deg", [r"^lon", r"^long", r"longitude", r"^x$", r"easting"]),
    "speed": ("m/s", [r"mean.*wind.*speed", r"wind.*speed", r"^ws", r"speed", r"^v$", r"mws"]),
    "k": ("-", [r"shape", r"weibull.*k", r"^k$", r"^k\b"]),
    "A": ("m/s", [r"scale", r"weibull.*a\b", r"weibull.*c\b", r"^a$", r"^c$"]),
    "wpd": ("W/m2", [r"power.*density", r"wpd", r"^pd"]),
    "temp": ("degC", [r"temp"]),
    "pressure": ("kPa", [r"press"]),
    "density": ("kg/m3", [r"density", r"^rho"]),
    "direction": ("deg", [r"direction", r"^wd", r"^dir"]),
}
REQUIRED = ["lat", "lon", "speed", "k", "A"]


def niwe_dir() -> Path:
    d = data_dir() / "raw" / "niwe"
    d.mkdir(parents=True, exist_ok=True)
    return d


def find_files() -> list[Path]:
    return sorted(p for p in niwe_dir().iterdir()
                  if p.suffix.lower() in (".csv", ".zip", ".xlsx", ".xls", ".gz") and not p.name.startswith(("~$", "PUT_")))


def _norm(h: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(h).lower()).strip()


def detect_columns(headers) -> dict:
    """Map canonical fields to file headers. User overrides in column_mapping.json win."""
    headers = list(headers)
    mapping = {}
    used = set()
    norm = {h: _norm(h) for h in headers}
    for field, (_, pats) in FIELDS.items():
        for pat in pats:
            hit = next((h for h in headers if h not in used and re.search(pat, norm[h])), None)
            if hit:
                mapping[field] = hit
                used.add(hit)
                break
    override = niwe_dir() / "column_mapping.json"
    if override.exists():
        mapping.update(json.loads(override.read_text()))
    return mapping


def _csv_source(path: Path):
    """File-like source for CSV reading. For a zip, the LARGEST .csv inside is used (NIWE's zip also holds
    metadata_150m.txt)."""
    suf = path.suffix.lower()
    if suf == ".zip":
        import zipfile
        zf = zipfile.ZipFile(path)
        csvs = [i for i in zf.infolist() if i.filename.lower().endswith(".csv")]
        if not csvs:
            raise ValueError(f"{path.name}: no .csv inside the zip ({zf.namelist()})")
        return zf.open(max(csvs, key=lambda i: i.file_size)), None
    return path, ("gzip" if suf == ".gz" else None)


def zip_metadata(path: Path) -> str | None:
    """Text of any .txt metadata file shipped inside the NIWE zip."""
    if path.suffix.lower() != ".zip":
        return None
    import zipfile
    with zipfile.ZipFile(path) as zf:
        txt = [n for n in zf.namelist() if n.lower().endswith(".txt")]
        return "\n\n".join(zf.read(n).decode("utf-8", "replace") for n in txt) or None


def _reader(path: Path, chunksize: int | None):
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
        return iter([df]) if chunksize else df
    src, comp = _csv_source(path)
    return pd.read_csv(src, compression=comp, chunksize=chunksize, low_memory=False)


def peek(path: Path, n: int = 5) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, nrows=n)
    src, comp = _csv_source(path)
    return pd.read_csv(src, compression=comp, nrows=n)


def standardise(chunk: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    missing = [f for f in REQUIRED if f not in mapping]
    if missing:
        raise ValueError(f"NIWE file: could not identify columns {missing}. Headers: {list(chunk.columns)[:40]}. "
                         "Create data/raw/niwe/column_mapping.json to map them.")
    out = pd.DataFrame({f: pd.to_numeric(chunk[c], errors="coerce") for f, c in mapping.items() if c in chunk.columns})
    # sanity on units
    if "pressure" in out and out["pressure"].median() > 200:      # given in hPa or Pa instead of kPa
        out["pressure"] = out["pressure"] / (10.0 if out["pressure"].median() < 2000 else 1000.0)
    if "lon" in out and out["lon"].median() < 40 and out["lat"].median() > 60:  # swapped lat/lon
        out["lat"], out["lon"] = out["lon"].copy(), out["lat"].copy()
    ok = out[REQUIRED].notna().all(axis=1) & (out["A"] > 0) & (out["k"] > 0.5) & (out["k"] < 10)
    out = out[ok]
    # derived: ground elevation estimate from 150 m pressure (ISA), used as a PINN feature
    if "pressure" in out:
        z150 = 44330.8 * (1 - (out["pressure"] / 101.325) ** 0.190263)
        out["elev_m"] = (z150 - 150.0).clip(lower=-50)
    else:
        out["elev_m"] = np.nan
    if "density" not in out:
        out["density"] = 1.225 * np.exp(-(out["elev_m"].fillna(0) + 150) / 8500.0)
    return out


def iter_chunks(path: Path | None = None, chunksize: int = 250_000):
    """Yield standardised chunks of the NIWE file."""
    path = path or _default_file()
    mapping = detect_columns(peek(path).columns)
    for ch in _reader(path, chunksize):
        yield standardise(ch, mapping)


def _default_file() -> Path:
    files = find_files()
    if not files:
        raise FileNotFoundError(f"No NIWE file found. Put the NIWE 150 m atlas file (csv/zip/xlsx) into {niwe_dir()}")
    return files[0]


def summary(path: Path | None = None, sample_every: int = 50) -> dict:
    """Quick description: rows, extent, ranges, detected mapping, and a thinned sample for maps."""
    path = path or _default_file()
    mapping = detect_columns(peek(path).columns)
    n, parts = 0, []
    stats = {}
    for ch in iter_chunks(path):
        n += len(ch)
        parts.append(ch.iloc[::sample_every])
        for c in ch.columns:
            s = stats.setdefault(c, [np.inf, -np.inf, 0.0, 0])
            s[0] = min(s[0], float(ch[c].min()))
            s[1] = max(s[1], float(ch[c].max()))
            s[2] += float(ch[c].sum())
            s[3] += int(ch[c].notna().sum())
    return {"file": str(path), "rows": n, "mapping": mapping,
            "ranges": {c: {"min": v[0], "max": v[1], "mean": v[2] / max(v[3], 1)} for c, v in stats.items()},
            "sample": pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()}


def nearest_points(lats, lons, path: Path | None = None, max_km: float = 2.0) -> pd.DataFrame:
    """NIWE grid point nearest to each query location (within max_km), via one chunked pass."""
    lats = np.asarray(lats, float)
    lons = np.asarray(lons, float)
    best_d = np.full(len(lats), np.inf)
    best = [None] * len(lats)
    for ch in iter_chunks(path):
        la, lo = ch["lat"].to_numpy(), ch["lon"].to_numpy()
        for i, (qa, qo) in enumerate(zip(lats, lons)):
            m = (np.abs(la - qa) < 0.05) & (np.abs(lo - qo) < 0.05)
            if not m.any():
                continue
            d = np.hypot((la[m] - qa) * 111.0, (lo[m] - qo) * 111.0 * np.cos(np.radians(qa)))
            j = int(np.argmin(d))
            if d[j] < best_d[i]:
                best_d[i] = d[j]
                best[i] = ch[m].iloc[j]
    rows = []
    for i in range(len(lats)):
        r = best[i].to_dict() if best[i] is not None and best_d[i] <= max_km else {}
        rows.append({"query_lat": lats[i], "query_lon": lons[i], "distance_km": best_d[i] if r else np.nan, **r})
    return pd.DataFrame(rows)
