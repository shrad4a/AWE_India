"""Local web server for the dashboard: a small JSON API on top of the service layer, plus the built React page (dashboard/web/dist).

Standard library only (no Flask/FastAPI to install). Start it with  python scripts/awe_cli.py dashboard-serve.

    GET /api/meta                 kite, counts, what is available
    GET /api/atlas                every atlas cell inside India (compact arrays)
    GET /api/outline              India's outline (GeoJSON)
    GET /api/protected            the grey protected-area layer (GeoJSON, display resolution)
    GET /api/check?lat=&lon=&live=0|1   verdict, place, protected-area check, atlas energy, and (live=1) the 7-day forecast
    GET /api/results              the validation and comparison tables behind "How well does it work?"
"""
from __future__ import annotations

import functools
import gzip
import json
import math
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from awe_atlas.dashboard import data as D
from awe_atlas.dashboard import live, service
from awe_atlas.utils.configuration import output_dir

WEB_DIST = Path(__file__).resolve().parents[3] / "dashboard" / "web" / "dist"
KITE_NAMES = {"e4-tud-20kw-25m2": "TU Delft 20 kW · 25 m²"}
HEADLINE_SUBSET = "AWE band 150-500 m"

_lock = threading.Lock()
_state: dict = {}


# ------------------------------------------------------------------------------------------------ helpers
def _clean(o):
    """Make anything JSON-safe: numpy scalars to Python, NaN/inf to null, DataFrames to records, dates to text."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, pd.DataFrame):
        return _clean(o.to_dict("records"))
    if isinstance(o, (np.ndarray, pd.Series)):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return o


def _r(a, nd):
    return [None if not np.isfinite(v) else round(float(v), nd) for v in np.asarray(a, float)]


def runtime() -> service.Runtime:
    with _lock:
        if "rt" not in _state:
            _state["rt"] = service.load_runtime()
        return _state["rt"]


def held_dir(meta: dict) -> Path:
    """Folder of the held-out E3 run. meta.json stores the path on the machine that built it; fall back to the standard place."""
    p = Path(meta.get("heldout_dir", ""))
    if p.exists():
        return p
    return output_dir() / "e3" / meta["config_id"] / f"heldout_train{meta['train']}_test{meta['test']}"


def csv_or_none(p: Path):
    if not p.exists() or p.stat().st_size == 0:
        return None
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return None


@functools.lru_cache(maxsize=512)
def _geocode(lat: float, lon: float) -> tuple:
    return tuple(sorted(live.reverse_geocode(lat, lon).items()))


def geocode(lat: float, lon: float) -> dict:
    d = dict(_geocode(round(lat, 3), round(lon, 3)))
    if not d:
        _geocode.cache_clear()          # do not remember a failed lookup
    return d


# ------------------------------------------------------------------------------------------------ payloads
def payload_meta() -> dict:
    rt = runtime()
    m = rt.meta
    c = rt.cells
    usable = c[c["in_india"] & c["evaluated"] & ~c["protected"]]
    od = output_dir()
    kite = KITE_NAMES.get(m["config_id"], f"{m['config_id']} · {m['rated_power_W'] / 1000:.0f} kW")
    return _clean({"kite": kite, "rated_kW": m["rated_power_W"] / 1000, "train": m["train"], "test": m["test"], "altitudes": m["altitudes_m"],
                   "n_cells": int(m.get("n_cells", len(c))), "n_not_evaluated": int(m.get("n_cells_not_evaluated", 0)),
                   "n_protected": int(m.get("n_cells_protected", 0)), "n_usable": int(len(usable)), "stride": m.get("stride"),
                   "boundary": bool(m.get("boundary_mask_used")), "built_utc": m.get("built_utc"), "season_days": m.get("season_days"),
                   "model_ok": rt.model is not None, "model_error": rt.model_error, "protected_ok": rt.protected is not None,
                   "has_outline": D.files()["boundary"].exists(), "has_display": D.files()["display"].exists(),
                   "has_results": {"validation": (od / "validation" / "bidirectional.csv").exists(),
                                   "e3": (held_dir(m) / "input_comparison_ci.csv").exists(), "e1": (od / "e1" / "summary_metrics.csv").exists()}})


def payload_atlas() -> dict:
    rt = runtime()
    c = rt.cells[rt.cells["in_india"]].reset_index(drop=True)
    ev, prot = c["evaluated"].to_numpy(bool), c["protected"].to_numpy(bool)
    st = np.where(~ev, 2, np.where(prot, 1, 0))
    K = D.MODEL_KEY
    names = sorted({str(x) for x in c.loc[prot & ev, "protected_name"].dropna()})
    nidx = {n: i for i, n in enumerate(names)}
    pn = [nidx.get(str(x), -1) if (p and e) else -1 for x, p, e in zip(c["protected_name"], prot, ev)]
    cf = 100 * c[f"CF_{K}"].to_numpy(float)
    mwh = c[f"CF_{K}"].to_numpy(float) * rt.meta["rated_power_W"] / 1000 * 8760 / 1000
    lat, lon = c["lat"].to_numpy(float), c["lon"].to_numpy(float)
    d = np.diff(np.unique(np.round(lat, 4)))
    e = np.diff(np.unique(np.round(lon, 4)))
    step = float(min(d[d > 1e-6].min(), e[e > 1e-6].min()))
    return _clean({"step": step, "lat": _r(lat, 3), "lon": _r(lon, 3), "st": st.tolist(), "cf": _r(cf, 2), "mwh": _r(mwh, 2),
                   "alt": _r(c[f"alt_{K}"], 0), "lo": _r(c[f"altband_lo_{K}"], 0), "hi": _r(c[f"altband_hi_{K}"], 0),
                   "pct": _r(c.get(f"pct_{K}", pd.Series(np.nan, index=c.index)), 1), "pn": pn, "names": names})


def _profiles():
    """Per-cell capacity factor by altitude and season from the held-out E3 run (cell_profile.npz), or None when the run predates it."""
    meta = runtime().meta                        # (takes the lock itself, so do it before taking it here)
    with _lock:
        if "prof" not in _state:
            f = held_dir(meta) / "cell_profile.npz"
            if not f.exists():
                _state["prof"] = None
            else:
                z = np.load(f)
                z = {k: z[k] for k in z.files}
                z["index"] = {(round(float(a), 3), round(float(b), 3)): i for i, (a, b) in enumerate(zip(z["lat"], z["lon"]))}
                _state["prof"] = z
        return _state["prof"]


def cell_profile_payload(lat: float, lon: float) -> dict | None:
    z = _profiles()
    if z is None:
        return None
    i = z["index"].get((round(lat, 3), round(lon, 3)))
    if i is None:
        return None
    w = z["weights"]
    out = {"altitudes": z["altitudes"], "months": z["months"], "days": z["days"]}
    for key in ("pinn", "era5"):
        cf = z[f"cf_{key}"][:, i, :]                        # (alt, month)
        ann = (cf * w[None, :]).sum(1)                      # season-weighted
        out[key] = 100 * ann
        k = int(np.argmax(ann))
        out[f"{key}_season"] = 100 * cf[k, :]               # by sampled season, at the annual best altitude
    return out


def payload_check(lat: float, lon: float, with_live: bool) -> dict:
    rt = runtime()
    rep = service.check_point(rt, lat, lon, geocode=geocode, with_live=with_live)
    c = rep.cell
    K = D.MODEL_KEY
    usable = rt.cells[rt.cells["in_india"] & rt.cells["evaluated"] & ~rt.cells["protected"]]
    label, why = rep.verdict
    pct = c.get(f"pct_{K}")
    show_cell = (not rep.outside_atlas) and (not rep.not_evaluated)
    out = {"lat": lat, "lon": lon, "verdict": label, "why": why,
           "percentile": float(pct) if (pct is not None and np.isfinite(pct) and label in ("Very good", "Good", "Moderate", "Weak")) else None,
           "n_usable": int(len(usable)), "outside_atlas": bool(rep.outside_atlas), "not_evaluated": bool(rep.not_evaluated),
           "not_evaluated_why": D.NOT_EVALUATED_WHY, "place": rep.place, "cell_km": rep.cell_km,
           "cell": {"lat": float(c["lat"]), "lon": float(c["lon"]), "elev_m": float(c["elev_km"]) * 1000},
           "inside": [{"name": x["name"], "desig": x["desig"]} for x in rep.inside[:5]],
           "nearest_pa": ({"name": rep.nearest_pa[0]["name"], "km": rep.nearest_pa[1]} if rep.nearest_pa[0] is not None else None),
           "protected_loaded": rt.protected is not None}
    if show_cell:
        out["atlas"] = {"cf_pct": 100 * float(c[f"CF_{K}"]), "mwh": rep.annual_kwh_pinn / 1000, "alt": float(c[f"alt_{K}"]),
                        "alt_lo": float(c[f"altband_lo_{K}"]), "alt_hi": float(c[f"altband_hi_{K}"])}
    if show_cell:
        pr = cell_profile_payload(float(c["lat"]), float(c["lon"]))
        if pr is not None:
            out["profile"] = pr
    if with_live:
        out["live_error"] = rep.live_error
        if rep.live is not None:
            h, dly, at = rep.live["hourly"], rep.live["daily"], rep.live["attrs"]
            out["live"] = {"t": [t.strftime("%Y-%m-%dT%H:%M") for t in h["time_ist"]], "wind100": _r(h["wind100_ms"], 2), "power": _r(h["power_kW"], 2),
                           "power_pl": _r(h["power_kW_powerlaw"], 2), "alt": _r(h["best_alt_m"], 0),
                           "daily": [{"date": str(r.date), "wind": float(r.mean_wind_100m_ms), "kw": float(r.mean_power_kW), "kwh": float(r.energy_kWh),
                                      "prod": float(r.hours_producing_pct), "alt": float(r.typical_best_alt_m)} for r in dly.itertuples()],
                       "total_kwh": float(h["power_kW"].sum()), "model": at.get("model"), "fetched_utc": at.get("fetched_utc"),
                       "blh_from_model": at.get("blh_source", "none") != "none", "network_used_pct": rep.live["network_used_pct"]}
    return _clean(out)


def payload_results() -> dict:
    rt = runtime()
    m = rt.meta
    od = output_dir()
    out: dict = {"train": m["train"], "test": m["test"], "kite": KITE_NAMES.get(m["config_id"], m["config_id"]), "n_cells": m.get("n_cells")}
    # --- wind-profile error against ERA5 (validate)
    b = csv_or_none(od / "validation" / "bidirectional.csv")
    if b is not None:
        b["train_years"] = b["train_years"].astype(str)
        b["test_year"] = b["test_year"].astype(str)
        sch = sorted(set(zip(b["train_years"], b["test_year"])))
        tr, te = sch[-1]
        for a, c in sch:
            if c == str(m["test"]):
                tr, te = a, c
        g = b[(b["train_years"] == tr) & (b["test_year"] == te)]
        head = g[g["subset"] == HEADLINE_SUBSET]
        v = {"train": tr, "test": te, "subset": HEADLINE_SUBSET,
             "rows": head[["model", "rmse_ms", "rmse_lo", "rmse_hi", "bias_ms"]].to_dict("records"),
             "by_subset": g[["subset", "model", "rmse_ms"]].to_dict("records")}
        p = csv_or_none(od / "validation" / "bidirectional_paired.csv")
        if p is not None:
            p["train_years"], p["test_year"] = p["train_years"].astype(str), p["test_year"].astype(str)
            v["paired"] = p[(p["train_years"] == tr) & (p["test_year"] == te) & (p["subset"] == HEADLINE_SUBSET)][["comparison", "delta_rmse_ms", "lo", "hi"]].to_dict("records")
        r = csv_or_none(od / "validation" / "regional.csv")
        if r is not None and {"subset", "test", "region", "model", "rmse_ms"} <= set(r.columns):
            rr = r[(r["subset"] == HEADLINE_SUBSET) & (r["test"] == "unseen region + unseen year")]
            v["regional"] = rr.groupby(["region", "model"], as_index=False)["rmse_ms"].mean().to_dict("records")
        out["validation"] = v
    # --- E3: one kite, five wind inputs
    hd = held_dir(m)
    cur, cmp_, sea = (csv_or_none(hd / n) for n in ("capacity_factor_by_altitude_ci.csv", "input_comparison_ci.csv", "capacity_factor_by_season.csv"))
    if cmp_ is not None:
        out["e3"] = {"curves": None if cur is None else cur.to_dict("records"), "comparison": cmp_.to_dict("records"),
                     "season": None if sea is None else sea.to_dict("records"), "season_days": m.get("season_days")}
    # --- E1: ERA5 against NIWE 150 m
    sm = csv_or_none(od / "e1" / "summary_metrics.csv")
    if sm is not None:
        e1 = {"summary": sm[sm["quantity"] == "speed"].to_dict("records")}
        rg = csv_or_none(od / "e1" / "by_region.csv")
        if rg is not None:
            e1["regions"] = rg.to_dict("records")
        cc = csv_or_none(od / "e1" / "cell_comparison.csv")
        if cc is not None and {"era5_speed", "niwe_speed"} <= set(cc.columns):
            cc = cc.dropna(subset=["era5_speed", "niwe_speed"])
            e1["n_cells"] = int(len(cc))
            if len(cc) > 2000:
                cc = cc.sample(2000, random_state=1)
            e1["scatter"] = {"niwe": _r(cc["niwe_speed"], 2), "era5": _r(cc["era5_speed"], 2)}
        out["e1"] = e1
    return _clean(out)


# ------------------------------------------------------------------------------------------------ http
class Handler(BaseHTTPRequestHandler):
    server_version = "AWEAtlas/1"

    def log_message(self, fmt, *args):       # quiet: only errors
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    def _send(self, code: int, body: bytes, ctype: str, cache: str = "no-cache"):
        gz = "gzip" in (self.headers.get("Accept-Encoding") or "") and len(body) > 2048 and ctype.split(";")[0] in (
            "application/json", "application/geo+json", "text/html", "text/css", "application/javascript", "text/javascript", "image/svg+xml")
        if gz:
            body = gzip.compress(body, 5)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        if gz:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, allow_nan=False, separators=(",", ":")).encode("utf-8"), "application/json; charset=utf-8")

    def _file(self, p: Path, ctype: str | None = None, cache: str = "no-cache"):
        self._send(200, p.read_bytes(), ctype or mimetypes.guess_type(str(p))[0] or "application/octet-stream", cache)

    def do_GET(self):
        u = urlparse(self.path)
        try:
            if u.path.startswith("/api/"):
                return self._api(u.path[5:], parse_qs(u.query))
            return self._static(u.path)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as e:                  # never kill the server for one bad request
            try:
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            except Exception:
                pass

    def _api(self, name: str, q: dict):
        if name == "health":
            return self._json({"status": "ok"})
        if name == "meta":
            return self._json(payload_meta())
        if name == "atlas":
            if "atlas" not in _state:
                _state["atlas"] = json.dumps(payload_atlas(), allow_nan=False, separators=(",", ":")).encode("utf-8")
            return self._send(200, _state["atlas"], "application/json; charset=utf-8")
        if name == "outline":
            p = D.files()["boundary"]
            return self._file(p, "application/geo+json") if p.exists() else self._json({"error": "no outline"}, 404)
        if name == "protected":
            p = D.files()["display"]
            return self._file(p, "application/geo+json") if p.exists() else self._json({"error": "no protected layer"}, 404)
        if name == "results":
            return self._json(payload_results())
        if name == "check":
            try:
                lat, lon = float(q["lat"][0]), float(q["lon"][0])
            except (KeyError, ValueError, IndexError):
                return self._json({"error": "give lat and lon as numbers"}, 400)
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                return self._json({"error": "latitude or longitude out of range"}, 400)
            return self._json(payload_check(lat, lon, q.get("live", ["1"])[0] != "0"))
        return self._json({"error": f"unknown endpoint {name}"}, 404)

    def _static(self, path: str):
        root = WEB_DIST.resolve()
        if not (root / "index.html").exists():
            return self._send(503, b"<h3>The dashboard page has not been built (dashboard/web/dist is missing).</h3>", "text/html; charset=utf-8")
        rel = path.lstrip("/") or "index.html"
        p = (root / rel).resolve()
        if root not in p.parents and p != root:        # no path traversal
            return self._send(403, b"forbidden", "text/plain")
        if p.is_file():
            hashed = rel.startswith("assets/")
            return self._file(p, cache="public, max-age=31536000, immutable" if hashed else "no-cache")
        return self._file(root / "index.html", "text/html; charset=utf-8")


def make_server(port: int = 8501, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    for p in range(port, port + 20):
        try:
            return ThreadingHTTPServer((host, p), Handler)
        except OSError:
            continue
    raise OSError(f"no free port between {port} and {port + 19}")


def serve(port: int = 8501, open_browser: bool = True) -> None:
    ok, missing = D.ready()
    if not ok:
        raise SystemExit(f"dashboard data missing ({', '.join(missing)}): run  python scripts/awe_cli.py dashboard-build  first")
    runtime()                                           # load once now, so the first page view is fast and errors show here
    srv = make_server(port)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"India AWE Atlas dashboard: {url}   (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        srv.server_close()
