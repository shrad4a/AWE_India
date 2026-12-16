"""End-to-end, reproducible site analysis (UI-independent).

    raw files -> harmonised profiles (data/processed) -> fixed-height series -> resource statistics
              -> AWE energy at altitudes -> altitude optimum -> experiment record

``run_site_analysis(config)`` is deterministic given its inputs; the experiment ID is derived from the
resolved configuration, code version and input checksums, and ``rerun(experiment_id)`` re-executes the
stored configuration.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from awe_atlas.atmospheric import wind_profiles as wp
from awe_atlas.atmospheric.quality_control import qc_profiles
from awe_atlas.awe.altitude import altitude_scan
from awe_atlas.awe.configurations import load_configurations
from awe_atlas.data_acquisition.common import load_table, save_table
from awe_atlas.data_acquisition.era5 import site_tag
from awe_atlas.utils.configuration import data_dir, load_default_config, output_dir
from awe_atlas.utils.provenance import (ProvenanceRecord, get_experiment, register_experiment, sha256_file,
                                        write_provenance)


def processed_path(source: str, lat: float, lon: float) -> Path:
    return data_dir() / "processed" / "profiles" / source.lower().replace("-", "") / site_tag(lat, lon)


def store_profiles(df: pd.DataFrame, source: str, lat: float, lon: float, inputs: list[str], steps: list[str]) -> Path:
    """Append-free store: a new processed file per call (timestamped); never overwrites."""
    base = processed_path(source, lat, lon)
    stamp = pd.Timestamp.now("UTC").strftime("%Y%m%dT%H%M%S")
    p = save_table(df, base / f"profiles_{stamp}")
    write_provenance(ProvenanceRecord(dataset_name=f"harmonised profiles ({source})", provider="India AWE Atlas processing",
                                      product_id="harmonised_profile_table", version="1", source_uri=";".join(inputs),
                                      temporal_coverage={"start": str(df.time_utc.min()), "end": str(df.time_utc.max())},
                                      spatial_coverage={"lat": lat, "lon": lon}, variables=list(df.columns),
                                      processing_steps=steps), p)
    return p


def list_processed(source: str | None = None) -> list[Path]:
    root = data_dir() / "processed" / "profiles"
    if not root.exists():
        return []
    files = [p for p in root.rglob("profiles_*") if p.suffix in (".parquet", ".gz")]
    if source:
        files = [p for p in files if p.parts[-3] == source.lower().replace("-", "")]
    return sorted(files)


def load_profiles(paths: list[Path]) -> pd.DataFrame:
    dfs = [load_table(p) for p in paths]
    df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=wp.HARMONISED_COLUMNS)
    if len(df):
        df["time_utc"] = pd.to_datetime(df["time_utc"])
        df = df.drop_duplicates(subset=["time_utc", "source", "level"], keep="first")
    return df


def run_site_analysis(config: dict) -> dict:
    """config keys: lat, lon, profile_files [paths], heights, awe_config_id, objective, allow_extrapolation."""
    cfg = load_default_config()
    heights = config.get("heights") or cfg["atmosphere"]["analysis_heights_agl_m"]
    files = [Path(p) for p in config["profile_files"]]
    checksums = {str(p): sha256_file(p) for p in files}
    prof = load_profiles(files)
    if prof.empty:
        raise ValueError("no profile data in the selected files")
    prof, qcrep = qc_profiles(prof, cfg["atmosphere"]["plausible_wind_speed_max_ms"])
    usable = prof[prof["qc_flag"] == 0]
    fh = wp.profiles_to_heights(usable, heights, allow_extrapolation=config.get("allow_extrapolation", False))
    spd = wp.to_wide(fh, "wind_speed_ms")
    rho = wp.to_wide(fh, "air_density_kgm3") if fh["air_density_kgm3"].notna().any() else None
    res = {"qc": qcrep.to_dict(), "profile_summary": wp.profile_summary(spd),
           "seasonal": wp.grouped_profiles(spd, "season")[0], "n_times": int(spd.shape[0]),
           "heights_without_data": [float(h) for h in spd.columns if spd[h].notna().sum() == 0]}
    awe = None
    if config.get("awe_config_id"):
        c = load_configurations()[config["awe_config_id"]]
        if c.missing_required():
            res["energy"] = {"error": f"configuration incomplete: {c.missing_required()}"}
        else:
            spd_ok = spd.loc[:, spd.notna().any()]
            awe = altitude_scan(c, spd_ok, rho, objective=config.get("objective", "annual_energy"),
                                wind_grid=np.arange(0, 40.25, 0.25), density_grid=np.round(np.arange(0.80, 1.40, 0.05), 3))
            res["energy"] = {"altitude_table": awe["table"], "optimum": awe["optimum"], "caveat": awe.get("caveat"),
                             "excluded_altitudes": awe["excluded_altitudes"], "uses_assumed_parameters": c.uses_assumptions}
    frozen = {**config, "profile_files": [str(p) for p in files], "heights": list(map(float, heights)),
              "defaults": {"atmosphere": cfg["atmosphere"], "energy": cfg["energy"]}}
    outputs = {"mean_profile": res["profile_summary"]["mean"].round(4).to_dict()}
    if awe and awe.get("optimum"):
        outputs["optimum"] = awe["optimum"]
    eid = register_experiment("site_analysis", frozen, checksums, outputs)
    res["experiment_id"] = eid
    exp_dir = output_dir() / "experiments" / eid
    res["profile_summary"].to_csv(exp_dir / "profile_summary.csv")
    if awe is not None and not awe["table"].empty:
        awe["table"].to_csv(exp_dir / "altitude_energy.csv", index=False)
    res["fixed_heights"] = fh
    return res


def rerun(experiment_id: str) -> dict:
    rec = get_experiment(experiment_id)
    if rec is None:
        raise KeyError(experiment_id)
    cfg = {k: v for k, v in rec["config_json"].items() if k != "defaults"}
    for p, chk in rec["input_checksums_json"].items():
        if not Path(p).exists() or sha256_file(p) != chk:
            raise RuntimeError(f"input {p} missing or changed since experiment {experiment_id}")
    return run_site_analysis(cfg)


def to_jsonable(obj):
    if isinstance(obj, pd.DataFrame):
        return json.loads(obj.reset_index().to_json(orient="records", date_format="iso"))
    if isinstance(obj, pd.Series):
        return json.loads(obj.to_json())
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj
