"""Configuration loading. YAML files in configs/, overridable through environment variables.

Environment variables (see .env.example):
  AWE_CONFIG_DIR, AWE_DATA_DIR, AWE_OUTPUT_DIR
Credentials are NEVER read from YAML; they come only from the environment or standard credential files
(~/.cdsapirc, ~/.netrc).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def config_dir() -> Path:
    return Path(os.environ.get("AWE_CONFIG_DIR", PROJECT_ROOT / "configs"))


def data_dir() -> Path:
    return Path(os.environ.get("AWE_DATA_DIR", PROJECT_ROOT / "data"))


def output_dir() -> Path:
    return Path(os.environ.get("AWE_OUTPUT_DIR", PROJECT_ROOT / "outputs"))


def load_yaml(name: str) -> dict[str, Any]:
    path = config_dir() / name
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_default_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = load_yaml("default.yaml")
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def load_data_sources() -> dict[str, Any]:
    return load_yaml("data_sources.yaml")


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def config_hash(cfg: dict[str, Any]) -> str:
    """Stable SHA-256 of a configuration (sorted-key JSON)."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()
