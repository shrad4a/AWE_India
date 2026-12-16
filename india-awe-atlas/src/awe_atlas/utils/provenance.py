"""Data provenance, immutable raw storage, manifests and the experiment registry.

* Every acquired file gets a ProvenanceRecord written next to it (``<file>.provenance.json``) and
  appended to ``data/manifest.jsonl``.
* Raw files are never overwritten: ``store_raw_bytes`` refuses to replace an existing file whose
  checksum differs.
* Every analysis run gets an experiment ID = sha256(resolved config + code version + input checksums)[:16]
  and is stored in a SQLite registry together with the frozen configuration.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import platform
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

from awe_atlas import __version__
from awe_atlas.utils.configuration import PROJECT_ROOT, config_hash, data_dir, output_dir


def utcnow_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def code_version() -> str:
    """Package version plus git commit if the project is a git checkout."""
    try:
        commit = subprocess.run(["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=5)
        if commit.returncode == 0:
            dirty = subprocess.run(["git", "-C", str(PROJECT_ROOT), "status", "--porcelain"],
                                   capture_output=True, text=True, timeout=5).stdout.strip()
            return f"{__version__}+g{commit.stdout.strip()}{'.dirty' if dirty else ''}"
    except (OSError, subprocess.SubprocessError):
        pass
    return __version__


@dataclasses.dataclass
class ProvenanceRecord:
    dataset_name: str
    provider: str
    product_id: str
    version: str | None
    source_uri: str
    retrieval_timestamp: str = dataclasses.field(default_factory=utcnow_iso)
    temporal_coverage: dict | None = None
    spatial_coverage: dict | None = None
    vertical_coverage: str | None = None
    variables: list[str] = dataclasses.field(default_factory=list)
    units: dict[str, str] = dataclasses.field(default_factory=dict)
    original_resolution: str | None = None
    processing_steps: list[str] = dataclasses.field(default_factory=list)
    software_version: str = dataclasses.field(default_factory=code_version)
    quality_control: dict | None = None
    checksum_sha256: str | None = None
    licence: str | None = None
    local_path: str | None = None
    acquisition_method: str | None = None  # e.g. arco_zarr, cds_api, earthdata_https, manual_upload
    synthetic: bool = False                 # True ONLY for labelled test fixtures
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def manifest_path() -> Path:
    return data_dir() / "manifest.jsonl"


def write_provenance(record: ProvenanceRecord, local_path: str | Path | None = None) -> Path | None:
    """Write sidecar JSON and append to the data manifest. Computes checksum when a file is given."""
    sidecar = None
    if local_path is not None:
        local_path = Path(local_path)
        record.local_path = str(local_path)
        if local_path.is_file():
            record.checksum_sha256 = sha256_file(local_path)
        sidecar = local_path.with_name(local_path.name + ".provenance.json")
        sidecar.write_text(json.dumps(record.to_dict(), indent=2, default=str))
    mp = manifest_path()
    mp.parent.mkdir(parents=True, exist_ok=True)
    with open(mp, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record.to_dict(), default=str) + "\n")
    return sidecar


def read_manifest() -> list[dict[str, Any]]:
    mp = manifest_path()
    if not mp.exists():
        return []
    return [json.loads(l) for l in mp.read_text().splitlines() if l.strip()]


class RawFileConflict(RuntimeError):
    pass


def store_raw_bytes(content: bytes, relpath: str | Path) -> Path:
    """Store bytes under data/raw immutably. Identical content is a no-op; different content raises."""
    target = data_dir() / "raw" / relpath
    target.parent.mkdir(parents=True, exist_ok=True)
    new_hash = hashlib.sha256(content).hexdigest()
    if target.exists():
        if sha256_file(target) == new_hash:
            return target
        raise RawFileConflict(f"Refusing to overwrite raw file with different content: {target}. "
                              "Raw data are immutable; store the new version under a new name.")
    tmp = target.with_suffix(target.suffix + ".part")
    tmp.write_bytes(content)
    tmp.replace(target)
    return target


# ---------------------------------------------------------------- experiment registry
def _db_path() -> Path:
    p = output_dir() / "experiments" / "registry.sqlite"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(_db_path())
    con.execute("""CREATE TABLE IF NOT EXISTS experiments (
        experiment_id TEXT PRIMARY KEY, created_utc TEXT, kind TEXT, code_version TEXT,
        config_json TEXT, input_checksums_json TEXT, outputs_json TEXT, platform TEXT, notes TEXT)""")
    return con


def experiment_id(config: dict, input_checksums: dict[str, str] | None = None) -> str:
    blob = json.dumps({"config": config_hash(config), "code": code_version(),
                       "inputs": input_checksums or {}}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def register_experiment(kind: str, config: dict, input_checksums: dict[str, str] | None = None,
                        outputs: dict[str, Any] | None = None, notes: str = "") -> str:
    """Record an analysis run. Re-registering identical inputs returns the same ID (idempotent)."""
    eid = experiment_id(config, input_checksums)
    exp_dir = output_dir() / "experiments" / eid
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
    with _connect() as con:
        con.execute("INSERT OR REPLACE INTO experiments VALUES (?,?,?,?,?,?,?,?,?)",
                    (eid, utcnow_iso(), kind, code_version(), json.dumps(config, default=str),
                     json.dumps(input_checksums or {}), json.dumps(outputs or {}, default=str),
                     platform.platform(), notes))
    return eid


def get_experiment(eid: str) -> dict[str, Any] | None:
    with _connect() as con:
        row = con.execute("SELECT * FROM experiments WHERE experiment_id=?", (eid,)).fetchone()
        if row is None:
            return None
        cols = [c[1] for c in con.execute("PRAGMA table_info(experiments)")]
    d = dict(zip(cols, row))
    for k in ("config_json", "input_checksums_json", "outputs_json"):
        d[k] = json.loads(d[k])
    return d


def list_experiments(limit: int = 100) -> list[dict[str, Any]]:
    with _connect() as con:
        rows = con.execute("SELECT experiment_id, created_utc, kind, code_version, notes FROM experiments "
                           "ORDER BY created_utc DESC LIMIT ?", (limit,)).fetchall()
    return [dict(zip(["experiment_id", "created_utc", "kind", "code_version", "notes"], r)) for r in rows]
