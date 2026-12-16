"""Shared helpers for acquisition: optional imports, table storage, HTTP with clear errors."""
from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd
import requests

from awe_atlas.utils.logging import get_logger

log = get_logger("acquisition")


class MissingDependency(ImportError):
    pass


class AuthenticationRequired(RuntimeError):
    pass


class SourceUnavailable(RuntimeError):
    pass


def require(module: str, extra: str = "data"):
    try:
        return importlib.import_module(module)
    except ImportError as e:  # pragma: no cover - environment dependent
        raise MissingDependency(f"Python package '{module}' is required for this operation. "
                                f"Install with: pip install -r requirements.txt (or pip install '.[{extra}]')") from e


def save_table(df: pd.DataFrame, path: str | Path) -> Path:
    """Parquet when pyarrow is available, otherwise gzip CSV (format recorded in the file name)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        importlib.import_module("pyarrow")
        p = path.with_suffix(".parquet")
        df.to_parquet(p, index=False)
    except ImportError:
        p = path.with_suffix(".csv.gz")
        df.to_csv(p, index=False)
        log.warning("pyarrow not installed; stored %s as CSV.gz instead of Parquet", p.name)
    return p


def load_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    df = pd.read_csv(path)
    if "time_utc" in df:
        df["time_utc"] = pd.to_datetime(df["time_utc"])
    return df


def http_get(url: str, timeout: float = 60.0, session: requests.Session | None = None, **kw) -> requests.Response:
    """GET with explicit error categories (authentication vs unavailable). Never returns a failed response."""
    s = session or requests.Session()
    try:
        r = s.get(url, timeout=timeout, **kw)
    except requests.RequestException as e:
        raise SourceUnavailable(f"network error contacting {url}: {e}") from e
    if r.status_code in (401, 403) and "urs.earthdata" in (r.url or ""):
        raise AuthenticationRequired(f"NASA Earthdata login required for {url}")
    if r.status_code in (401,):
        raise AuthenticationRequired(f"authentication required for {url} (HTTP 401)")
    if r.status_code == 403:
        raise SourceUnavailable(f"access forbidden for {url} (HTTP 403) — check credentials, licence "
                                "acceptance, or network/proxy policy")
    if r.status_code == 404:
        raise SourceUnavailable(f"not found: {url} (HTTP 404)")
    if r.status_code >= 400:
        raise SourceUnavailable(f"HTTP {r.status_code} from {url}")
    return r
