"""India AWE Atlas JSON API and optional React frontend server."""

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


WEB_DIST = (
    Path(__file__).resolve().parents[3]
    / "dashboard"
    / "web"
    / "dist"
)

KITE_NAMES = {
    "e4-tud-20kw-25m2": "TU Delft 20 kW · 25 m²"
}

HEADLINE_SUBSET = "AWE band 150-500 m"

_lock = threading.Lock()
_state: dict = {}


# ============================================================
# Helpers
# ============================================================

def _clean(o):
    """Convert NumPy, Pandas and dates into JSON-safe values."""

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

    if isinstance(o, pd.Timestamp):
        return o.isoformat()

    if hasattr(o, "isoformat"):
        return o.isoformat()

    return o


def _r(a, nd):
    return [
        None if not np.isfinite(v) else round(float(v), nd)
        for v in np.asarray(a, float)
    ]


def runtime() -> service.Runtime:
    """Load the dashboard runtime once per server process."""

    with _lock:
        if "rt" not in _state:
            _state["rt"] = service.load_runtime()

        return _state["rt"]


def held_dir(meta: dict) -> Path:
    """Resolve the E3 held-out results directory."""

    p = Path(meta.get("heldout_dir", ""))

    if p.exists():
        return p

    return (
        output_dir()
        / "e3"
        / meta["config_id"]
        / f"heldout_train{meta['train']}_test{meta['test']}"
    )


def csv_or_none(p: Path):
    if not p.exists() or p.stat().st_size == 0:
        return None

    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return None


@functools.lru_cache(maxsize=512)
def _geocode(lat: float, lon: float) -> tuple:
    return tuple(
        sorted(live.reverse_geocode(lat, lon).items())
    )


def geocode(lat: float, lon: float) -> dict:
    d = dict(_geocode(round(lat, 3), round(lon, 3)))

    if not d:
        _geocode.cache_clear()

    return d


# ============================================================
# API Payloads
# ============================================================

def payload_meta() -> dict:
    rt = runtime()

    m = rt.meta
    c = rt.cells
    od = output_dir()

    usable = c[
        c["in_india"]
        & c["evaluated"]
        & ~c["protected"]
    ]

    kite = KITE_NAMES.get(
        m["config_id"],
        f"{m['config_id']} · {m['rated_power_W'] / 1000:.0f} kW"
    )

    files = D.files()

    return _clean({
        "kite": kite,
        "rated_kW": m["rated_power_W"] / 1000,
        "train": m["train"],
        "test": m["test"],
        "altitudes": m["altitudes_m"],

        "n_cells": int(m.get("n_cells", len(c))),
        "n_not_evaluated": int(
            m.get("n_cells_not_evaluated", 0)
        ),
        "n_protected": int(
            m.get("n_cells_protected", 0)
        ),
        "n_usable": int(len(usable)),

        "stride": m.get("stride"),
        "boundary": bool(m.get("boundary_mask_used")),
        "built_utc": m.get("built_utc"),
        "season_days": m.get("season_days"),

        "model_ok": rt.model is not None,
        "model_error": rt.model_error,

        # Check file availability without loading GIS geometry.
        "protected_ok": (
            files["protected"].exists()
        ),

        "has_outline": files["boundary"].exists(),
        "has_display": files["display"].exists(),

        "has_results": {
            "validation": (
                od / "validation" / "bidirectional.csv"
            ).exists(),

            "e3": (
                held_dir(m) / "input_comparison_ci.csv"
            ).exists(),

            "e1": (
                od / "e1" / "summary_metrics.csv"
            ).exists(),
        },
    })


def payload_atlas() -> dict:
    rt = runtime()

    c = rt.cells[
        rt.cells["in_india"]
    ].reset_index(drop=True)

    ev = c["evaluated"].to_numpy(bool)
    prot = c["protected"].to_numpy(bool)

    st = np.where(
        ~ev,
        2,
        np.where(prot, 1, 0)
    )

    K = D.MODEL_KEY

    names = sorted({
        str(x)
        for x in c.loc[
            prot & ev, "protected_name"
        ].dropna()
    })

    nidx = {
        n: i for i, n in enumerate(names)
    }

    pn = [
        nidx.get(str(x), -1) if (p and e) else -1
        for x, p, e in zip(
            c["protected_name"],
            prot,
            ev
        )
    ]

    cf = 100 * c[f"CF_{K}"].to_numpy(float)

    mwh = (
        c[f"CF_{K}"].to_numpy(float)
        * rt.meta["rated_power_W"]
        / 1000
        * 8760
        / 1000
    )

    lat = c["lat"].to_numpy(float)
    lon = c["lon"].to_numpy(float)

    d = np.diff(np.unique(np.round(lat, 4)))
    e = np.diff(np.unique(np.round(lon, 4)))

    step = float(
        min(
            d[d > 1e-6].min(),
            e[e > 1e-6].min()
        )
    )

    return _clean({
        "step": step,
        "lat": _r(lat, 3),
        "lon": _r(lon, 3),
        "st": st.tolist(),
        "cf": _r(cf, 2),
        "mwh": _r(mwh, 2),
        "alt": _r(c[f"alt_{K}"], 0),
        "lo": _r(c[f"altband_lo_{K}"], 0),
        "hi": _r(c[f"altband_hi_{K}"], 0),
        "pct": _r(
            c.get(
                f"pct_{K}",
                pd.Series(np.nan, index=c.index)
            ),
            1
        ),
        "pn": pn,
        "names": names,
    })


def _profiles():
    """Load per-cell altitude profiles only when required."""

    meta = runtime().meta

    with _lock:
        if "prof" not in _state:

            f = held_dir(meta) / "cell_profile.npz"

            if not f.exists():
                _state["prof"] = None

            else:
                z = np.load(f)

                z = {
                    k: z[k]
                    for k in z.files
                }

                z["index"] = {
                    (
                        round(float(a), 3),
                        round(float(b), 3)
                    ): i

                    for i, (a, b) in enumerate(
                        zip(z["lat"], z["lon"])
                    )
                }

                _state["prof"] = z

        return _state["prof"]


def cell_profile_payload(
    lat: float,
    lon: float
) -> dict | None:

    z = _profiles()

    if z is None:
        return None

    i = z["index"].get(
        (round(lat, 3), round(lon, 3))
    )

    if i is None:
        return None

    w = z["weights"]

    out = {
        "altitudes": z["altitudes"],
        "months": z["months"],
        "days": z["days"],
    }

    for key in ("pinn", "era5"):

        cf = z[f"cf_{key}"][:, i, :]

        ann = (
            cf * w[None, :]
        ).sum(1)

        out[key] = 100 * ann

        k = int(np.argmax(ann))

        out[f"{key}_season"] = (
            100 * cf[k, :]
        )

    return out


def payload_check(
    lat: float,
    lon: float,
    with_live: bool
) -> dict:

    rt = runtime()

    rep = service.check_point(
        rt,
        lat,
        lon,
        geocode=geocode,
        with_live=with_live,
    )

    c = rep.cell
    K = D.MODEL_KEY

    usable = rt.cells[
        rt.cells["in_india"]
        & rt.cells["evaluated"]
        & ~rt.cells["protected"]
    ]

    label, why = rep.verdict

    pct = c.get(f"pct_{K}")

    show_cell = (
        not rep.outside_atlas
        and not rep.not_evaluated
    )

    out = {
        "lat": lat,
        "lon": lon,
        "verdict": label,
        "why": why,

        "percentile": (
            float(pct)
            if (
                pct is not None
                and np.isfinite(pct)
                and label in (
                    "Very good",
                    "Good",
                    "Moderate",
                    "Weak",
                )
            )
            else None
        ),

        "n_usable": int(len(usable)),
        "outside_atlas": bool(rep.outside_atlas),
        "not_evaluated": bool(rep.not_evaluated),

        "not_evaluated_why": D.NOT_EVALUATED_WHY,

        "place": rep.place,
        "cell_km": rep.cell_km,

        "cell": {
            "lat": float(c["lat"]),
            "lon": float(c["lon"]),
            "elev_m": float(c["elev_km"]) * 1000,
        },

        "inside": [
            {
                "name": x["name"],
                "desig": x["desig"],
            }
            for x in rep.inside[:5]
        ],

        "nearest_pa": (
            {
                "name": rep.nearest_pa[0]["name"],
                "km": rep.nearest_pa[1],
            }
            if rep.nearest_pa[0] is not None
            else None
        ),

        "protected_loaded": (
            rt.protected is not None
        ),
    }

    if show_cell:

        out["atlas"] = {
            "cf_pct": 100 * float(c[f"CF_{K}"]),
            "mwh": rep.annual_kwh_pinn / 1000,
            "alt": float(c[f"alt_{K}"]),
            "alt_lo": float(c[f"altband_lo_{K}"]),
            "alt_hi": float(c[f"altband_hi_{K}"]),
        }

        pr = cell_profile_payload(
            float(c["lat"]),
            float(c["lon"])
        )

        if pr is not None:
            out["profile"] = pr

    if with_live:

        out["live_error"] = rep.live_error

        if rep.live is not None:

            h = rep.live["hourly"]
            dly = rep.live["daily"]
            at = rep.live["attrs"]

            out["live"] = {
                "t": [
                    t.strftime("%Y-%m-%dT%H:%M")
                    for t in h["time_ist"]
                ],

                "wind100": _r(h["wind100_ms"], 2),
                "power": _r(h["power_kW"], 2),
                "power_pl": _r(
                    h["power_kW_powerlaw"], 2
                ),
                "alt": _r(h["best_alt_m"], 0),

                "daily": [
                    {
                        "date": str(r.date),
                        "wind": float(r.mean_wind_100m_ms),
                        "kw": float(r.mean_power_kW),
                        "kwh": float(r.energy_kWh),
                        "prod": float(r.hours_producing_pct),
                        "alt": float(r.typical_best_alt_m),
                    }
                    for r in dly.itertuples()
                ],

                "total_kwh": float(
                    h["power_kW"].sum()
                ),

                "model": at.get("model"),
                "fetched_utc": at.get("fetched_utc"),

                "blh_from_model": (
                    at.get("blh_source", "none") != "none"
                ),

                "network_used_pct": (
                    rep.live["network_used_pct"]
                ),
            }

    return _clean(out)


def payload_results() -> dict:

    rt = runtime()
    m = rt.meta
    od = output_dir()

    out = {
        "train": m["train"],
        "test": m["test"],
        "kite": KITE_NAMES.get(
            m["config_id"],
            m["config_id"]
        ),
        "n_cells": m.get("n_cells"),
    }

    # --------------------------------------------------------
    # Wind-profile validation
    # --------------------------------------------------------

    b = csv_or_none(
        od / "validation" / "bidirectional.csv"
    )

    if b is not None:

        b["train_years"] = b["train_years"].astype(str)
        b["test_year"] = b["test_year"].astype(str)

        sch = sorted(
            set(
                zip(
                    b["train_years"],
                    b["test_year"]
                )
            )
        )

        tr, te = sch[-1]

        for a, c in sch:
            if c == str(m["test"]):
                tr, te = a, c

        g = b[
            (b["train_years"] == tr)
            & (b["test_year"] == te)
        ]

        head = g[
            g["subset"] == HEADLINE_SUBSET
        ]

        v = {
            "train": tr,
            "test": te,
            "subset": HEADLINE_SUBSET,

            "rows": head[
                [
                    "model",
                    "rmse_ms",
                    "rmse_lo",
                    "rmse_hi",
                    "bias_ms",
                ]
            ].to_dict("records"),

            "by_subset": g[
                [
                    "subset",
                    "model",
                    "rmse_ms",
                ]
            ].to_dict("records"),
        }

        p = csv_or_none(
            od / "validation" / "bidirectional_paired.csv"
        )

        if p is not None:

            p["train_years"] = p["train_years"].astype(str)
            p["test_year"] = p["test_year"].astype(str)

            v["paired"] = p[
                (p["train_years"] == tr)
                & (p["test_year"] == te)
                & (p["subset"] == HEADLINE_SUBSET)
            ][
                [
                    "comparison",
                    "delta_rmse_ms",
                    "lo",
                    "hi",
                ]
            ].to_dict("records")

        r = csv_or_none(
            od / "validation" / "regional.csv"
        )

        if (
            r is not None
            and {
                "subset",
                "test",
                "region",
                "model",
                "rmse_ms",
            } <= set(r.columns)
        ):

            rr = r[
                (r["subset"] == HEADLINE_SUBSET)
                & (r["test"] == "unseen region + unseen year")
            ]

            v["regional"] = (
                rr.groupby(
                    ["region", "model"],
                    as_index=False
                )["rmse_ms"]
                .mean()
                .to_dict("records")
            )

        out["validation"] = v

    # --------------------------------------------------------
    # E3 energy comparison
    # --------------------------------------------------------

    hd = held_dir(m)

    cur, cmp_, sea = (
        csv_or_none(hd / n)
        for n in (
            "capacity_factor_by_altitude_ci.csv",
            "input_comparison_ci.csv",
            "capacity_factor_by_season.csv",
        )
    )

    if cmp_ is not None:

        out["e3"] = {
            "curves": (
                None
                if cur is None
                else cur.to_dict("records")
            ),

            "comparison": cmp_.to_dict("records"),

            "season": (
                None
                if sea is None
                else sea.to_dict("records")
            ),

            "season_days": m.get("season_days"),
        }

    # --------------------------------------------------------
    # E1 ERA5 versus NIWE comparison
    # --------------------------------------------------------

    sm = csv_or_none(
        od / "e1" / "summary_metrics.csv"
    )

    if sm is not None:

        e1 = {
            "summary": sm[
                sm["quantity"] == "speed"
            ].to_dict("records")
        }

        rg = csv_or_none(
            od / "e1" / "by_region.csv"
        )

        if rg is not None:
            e1["regions"] = rg.to_dict("records")

        cc = csv_or_none(
            od / "e1" / "cell_comparison.csv"
        )

        if (
            cc is not None
            and {"era5_speed", "niwe_speed"} <= set(cc.columns)
        ):

            cc = cc.dropna(
                subset=["era5_speed", "niwe_speed"]
            )

            e1["n_cells"] = int(len(cc))

            if len(cc) > 2000:
                cc = cc.sample(
                    2000,
                    random_state=1
                )

            e1["scatter"] = {
                "niwe": _r(cc["niwe_speed"], 2),
                "era5": _r(cc["era5_speed"], 2),
            }

        out["e1"] = e1

    return _clean(out)


# ============================================================
# HTTP Server
# ============================================================

class Handler(BaseHTTPRequestHandler):

    server_version = "AWEAtlas/1"

    def log_message(self, fmt, *args):
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    def _send(
        self,
        code: int,
        body: bytes,
        ctype: str,
        cache: str = "no-cache",
    ):

        gz = (
            "gzip" in (
                self.headers.get("Accept-Encoding") or ""
            )
            and len(body) > 2048
            and ctype.split(";")[0] in (
                "application/json",
                "application/geo+json",
                "text/html",
                "text/css",
                "application/javascript",
                "text/javascript",
                "image/svg+xml",
            )
        )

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
        body = json.dumps(
            obj,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")

        self._send(
            code,
            body,
            "application/json; charset=utf-8",
        )

    def _file(
        self,
        p: Path,
        ctype: str | None = None,
        cache: str = "no-cache",
    ):

        self._send(
            200,
            p.read_bytes(),
            ctype or mimetypes.guess_type(str(p))[0]
            or "application/octet-stream",
            cache,
        )

    def do_HEAD(self):
        """Lightweight HEAD response for hosting-platform probes."""

        if self.path.split("?")[0] in (
            "/",
            "/api/health",
        ):

            body = b'{"status":"ok"}'

            self.send_response(200)
            self.send_header(
                "Content-Type",
                "application/json; charset=utf-8",
            )
            self.send_header(
                "Content-Length",
                str(len(body)),
            )
            self.send_header(
                "Cache-Control",
                "no-cache",
            )
            self.end_headers()

        else:
            self.send_response(404)
            self.end_headers()

    def do_GET(self):

        u = urlparse(self.path)

        try:

            if u.path.startswith("/api/"):
                return self._api(
                    u.path[5:],
                    parse_qs(u.query),
                )

            return self._static(u.path)

        except (
            BrokenPipeError,
            ConnectionResetError,
        ):
            return

        except Exception as e:

            try:
                self._json({
                    "error": f"{type(e).__name__}: {e}"
                }, 500)

            except (
                BrokenPipeError,
                ConnectionResetError,
            ):
                pass

    def _api(self, name: str, q: dict):

        # Lightweight health check.
        if name == "health":
            return self._json({
                "status": "ok"
            })

        if name == "meta":
            return self._json(payload_meta())

        if name == "atlas":

            if "atlas" not in _state:

                _state["atlas"] = json.dumps(
                    payload_atlas(),
                    allow_nan=False,
                    separators=(",", ":"),
                ).encode("utf-8")

            return self._send(
                200,
                _state["atlas"],
                "application/json; charset=utf-8",
            )

        if name == "outline":

            p = D.files()["boundary"]

            return (
                self._file(
                    p,
                    "application/geo+json"
                )
                if p.exists()
                else self._json({
                    "error": "no outline"
                }, 404)
            )

        if name == "protected":

            p = D.files()["display"]

            return (
                self._file(
                    p,
                    "application/geo+json"
                )
                if p.exists()
                else self._json({
                    "error": "no protected layer"
                }, 404)
            )

        if name == "results":
            return self._json(payload_results())

        if name == "check":

            try:
                lat = float(q["lat"][0])
                lon = float(q["lon"][0])

            except (
                KeyError,
                ValueError,
                IndexError,
            ):
                return self._json({
                    "error": "give lat and lon as numbers"
                }, 400)

            if not (
                -90 <= lat <= 90
                and -180 <= lon <= 180
            ):

                return self._json({
                    "error": "latitude or longitude out of range"
                }, 400)

            with_live = (
                q.get("live", ["1"])[0] != "0"
            )

            return self._json(
                payload_check(
                    lat,
                    lon,
                    with_live,
                )
            )

        return self._json({
            "error": f"unknown endpoint {name}"
        }, 404)

    def _static(self, path: str):

        root = WEB_DIST.resolve()

        # This is an API-only cloud deployment.
        # Vercel serves the React frontend separately.
        if not (root / "index.html").exists():

            return self._send(
                200,
                b"India AWE Atlas API is running. Use /api/health.",
                "text/plain; charset=utf-8",
            )

        rel = path.lstrip("/") or "index.html"
        p = (root / rel).resolve()

        if root not in p.parents and p != root:
            return self._send(
                403,
                b"forbidden",
                "text/plain",
            )

        if p.is_file():

            hashed = rel.startswith("assets/")

            return self._file(
                p,
                cache=(
                    "public, max-age=31536000, immutable"
                    if hashed
                    else "no-cache"
                ),
            )

        return self._file(
            root / "index.html",
            "text/html; charset=utf-8",
        )


# ============================================================
# Server Startup
# ============================================================

def make_server(
    port: int = 8501,
    host: str = "127.0.0.1",
) -> ThreadingHTTPServer:

    for p in range(port, port + 20):

        try:
            return ThreadingHTTPServer(
                (host, p),
                Handler,
            )

        except OSError:
            continue

    raise OSError(
        f"no free port between {port} and {port + 19}"
    )


def serve(
    port: int = 8501,
    open_browser: bool = True,
) -> None:

    ok, missing = D.ready()

    if not ok:

        raise SystemExit(
            f"dashboard data missing ({', '.join(missing)}): "
            "run python scripts/awe_cli.py dashboard-build first"
        )

    runtime()

    srv = make_server(port)

    url = (
        f"http://127.0.0.1:"
        f"{srv.server_address[1]}/"
    )

    print(
        f"India AWE Atlas dashboard: {url} (Ctrl+C to stop)",
        flush=True,
    )

    if open_browser:

        threading.Timer(
            0.6,
            lambda: webbrowser.open(url),
        ).start()

    try:
        srv.serve_forever()

    except KeyboardInterrupt:
        print("stopped")

    finally:
        srv.server_close()