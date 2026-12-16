"""AWE configuration database (YAML). Parameters are traceable records; null = unknown."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from awe_atlas.utils.configuration import config_dir, data_dir

REQUIRED_FOR_CYCLE_MODEL = [
    "projected_area_m2", "lift_coefficient_out", "drag_coefficient_out", "lift_coefficient_in", "drag_coefficient_in",
    "elevation_angle_out_deg", "elevation_angle_in_deg", "tether_diameter_m", "tether_drag_coefficient",
    "tether_length_min_m", "tether_length_max_m", "max_tether_force_N", "max_reel_out_speed_ms",
    "max_reel_in_speed_ms", "generator_efficiency", "motor_efficiency", "rated_power_W", "cut_in_wind_ms",
    "cut_out_wind_ms", "min_altitude_m", "max_altitude_m"]

EVIDENCE = ("published", "derived", "assumption", "user")


@dataclass
class AWEConfiguration:
    id: str
    name: str
    architecture: str
    parameters: dict
    wing_type: str = ""
    reference: str = ""
    notes: str = ""
    origin: str = "builtin"
    extra: dict = field(default_factory=dict)

    def value(self, key: str):
        rec = self.parameters.get(key)
        return None if rec is None else rec.get("value")

    def values(self) -> dict:
        return {k: r.get("value") for k, r in self.parameters.items()}

    def missing_required(self) -> list[str]:
        return [k for k in REQUIRED_FOR_CYCLE_MODEL if self.value(k) is None]

    def evidence_summary(self) -> dict:
        out = {}
        for r in self.parameters.values():
            e = r.get("evidence") or "unknown"
            out[e] = out.get(e, 0) + 1
        return out

    @property
    def uses_assumptions(self) -> bool:
        return any((r.get("evidence") == "assumption") for r in self.parameters.values())

    def with_values(self, **overrides) -> "AWEConfiguration":
        c = copy.deepcopy(self)
        for k, v in overrides.items():
            c.parameters.setdefault(k, {"unit": "", "source": "override", "uncertainty": None, "evidence": "user"})
            c.parameters[k]["value"] = v
        return c

    def to_dict(self) -> dict:
        return dict(id=self.id, name=self.name, architecture=self.architecture, wing_type=self.wing_type,
                    reference=self.reference, notes=self.notes, parameters=self.parameters)


def _user_file() -> Path:
    return data_dir() / "reference" / "user_awe_configurations.yaml"


def load_configurations() -> dict[str, AWEConfiguration]:
    out = {}
    for path, origin in ((config_dir() / "awe_configurations.yaml", "builtin"), (_user_file(), "user")):
        if not path.exists():
            continue
        for c in (yaml.safe_load(path.read_text()) or {}).get("configurations", []):
            out[c["id"]] = AWEConfiguration(id=c["id"], name=c.get("name", c["id"]), architecture=c.get("architecture", ""),
                                            parameters=c.get("parameters", {}), wing_type=c.get("wing_type", ""),
                                            reference=c.get("reference", ""), notes=c.get("notes", ""), origin=origin)
    return out


def validate_parameter_record(rec: dict) -> list[str]:
    errs = []
    if rec.get("value") is not None and not rec.get("source"):
        errs.append("value given without a source")
    if rec.get("evidence") not in (None,) + EVIDENCE:
        errs.append(f"invalid evidence category {rec.get('evidence')}")
    u = rec.get("uncertainty")
    if u:
        if u.get("type") in ("uniform", "range") and not (u.get("low") is not None and u.get("high") is not None and u["low"] <= u["high"]):
            errs.append("uncertainty range must have low <= high")
        if u.get("type") == "normal" and not (u.get("sd", 0) > 0):
            errs.append("normal uncertainty needs sd > 0")
    return errs


def save_user_configuration(cfg: AWEConfiguration) -> Path:
    """Persist a user configuration. Built-in IDs cannot be overwritten."""
    builtin = {c.id for c in load_configurations().values() if c.origin == "builtin"}
    if cfg.id in builtin:
        raise ValueError(f"'{cfg.id}' is a built-in configuration; choose a new id")
    for k, r in cfg.parameters.items():
        errs = validate_parameter_record(r)
        if errs:
            raise ValueError(f"parameter {k}: {errs}")
    path = _user_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = yaml.safe_load(path.read_text()) if path.exists() else {}
    doc = doc or {}
    lst = [c for c in doc.get("configurations", []) if c["id"] != cfg.id] + [cfg.to_dict()]
    path.write_text(yaml.safe_dump({"configurations": lst}, sort_keys=False))
    return path
