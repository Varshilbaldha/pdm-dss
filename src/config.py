"""Central configuration loader with safe path resolution for the Dual-Module PdM DSS."""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load YAML configuration and local .env variables safely."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if not isinstance(cfg, dict):
        raise ValueError("config.yaml must parse into a valid dictionary.")
    return cfg


def resolve_project_path(relative_path: str) -> Path:
    """Resolve a path relative to PROJECT_ROOT and block directory traversal (SEC-04)."""
    candidate = (PROJECT_ROOT / relative_path).resolve()
    if not candidate.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"Unsafe path outside project root blocked: {relative_path!r}")
    return candidate


def get_env(key: str, default: Optional[str] = None) -> Optional[str]:
    """Read an environment variable without exposing secrets in config.yaml."""
    return os.getenv(key, default)