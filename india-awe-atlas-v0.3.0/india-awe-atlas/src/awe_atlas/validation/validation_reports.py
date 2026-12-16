"""Station-level validation report assembly (ERA5 vs IGRA, MERRA-2 vs IGRA, ERA5 vs MERRA-2).

Wording rule enforced here: comparisons against IGRA are 'validation against independent
radiosonde observations'; ERA5 vs MERRA-2 is 'inter-reanalysis comparison' and is never called
validation.
"""
from __future__ import annotations

import pandas as pd

from awe_atlas.validation.matching import match_profiles
from awe_atlas.validation.metrics import stratified, validate_pairs


def station_report(model_df: pd.DataFrame, obs_df: pd.DataFrame, station_id: str, source: str,
                   cfg: dict | None = None) -> dict:
    cfg = cfg or {}
    pairs, mstats = match_profiles(model_df, obs_df, cfg.get("max_time_offset_minutes", 30),
                                   cfg.get("max_height_agl_m", 3000.0))
    rep = {"station_id": station_id, "model_source": source,
           "comparison_type": "validation against independent radiosonde observations (IGRA v2.2)",
           "matching": mstats, "overall": validate_pairs(pairs, n_boot=cfg.get("bootstrap_iterations", 500),
                                                         block_days=cfg.get("bootstrap_block_length_days", 10),
                                                         seed=cfg.get("random_seed", 0)) if not pairs.empty else {"n": 0},
           "by_height": stratified(pairs, "height", min_n=cfg.get("min_samples_per_bin", 30)),
           "by_season": stratified(pairs, "season", min_n=cfg.get("min_samples_per_bin", 30)),
           "pairs": pairs}
    if pairs.empty:
        rep["conclusion"] = "No matched samples — validation cannot be established for this station/period."
    return rep


def inter_reanalysis(era5_h: pd.DataFrame, merra_h: pd.DataFrame) -> pd.DataFrame:
    """ERA5 vs MERRA-2 at common fixed heights and common times (MERRA-2 3-hourly)."""
    a = era5_h[["time_utc", "height_agl_m", "u_ms", "v_ms"]].rename(columns={"u_ms": "u_mod", "v_ms": "v_mod"})
    b = merra_h[["time_utc", "height_agl_m", "u_ms", "v_ms"]].rename(columns={"u_ms": "u_obs", "v_ms": "v_obs"})
    j = a.merge(b, on=["time_utc", "height_agl_m"]).rename(columns={"time_utc": "obs_time"})
    from awe_atlas.atmospheric.wind_calculations import wind_direction_met, wind_speed
    j["spd_mod"], j["spd_obs"] = wind_speed(j.u_mod, j.v_mod), wind_speed(j.u_obs, j.v_obs)
    j["dir_mod"], j["dir_obs"] = wind_direction_met(j.u_mod, j.v_mod), wind_direction_met(j.u_obs, j.v_obs)
    out = stratified(j, "height", bins=sorted(set([0] + list(j.height_agl_m.unique() + 1e-6))))
    out.attrs["comparison_type"] = "inter-reanalysis comparison (ERA5 minus MERRA-2); NOT validation"
    return out
