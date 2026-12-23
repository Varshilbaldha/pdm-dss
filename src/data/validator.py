"""
===============================================================================
FILE: src/data/validator.py
PHASE: Phase 2 — Step 2 (Strict Schema Validator & CSV Injection Sanitizer)
SRS ALIGNMENT: FR-01 (Schema Validation), SEC-02 (Byte/Row DoS Caps),
               SEC-03 (CSV Formula-Injection Defense / CWE-1236)
===============================================================================

PURPOSE (What this file does):
    Owns structural validation and safe CSV I/O at the ingestion & export
    boundaries — WITHOUT duplicating physical sensor checks already handled by
    `src/data/sensor_health.py`:
        1. Single JSON Snapshot Validation (`AI4ISnapshotInput`):
           Validates API JSON payloads using Pydantic v2 (`extra="forbid"`),
           accepts both canonical UCI headers and clean snake_case API keys,
           blocks Python/NumPy booleans and non-finite floats, and exports a
           canonical dict ready for `check_single_row_health()`.
        2. Safe CSV Loading (`validate_and_load_csv`):
           Loads local files or raw API upload bytes safely with pre-read byte
           limits, null-byte binary upload rejection, bounded `nrows + 1` row
           checks, UTF-8 BOM stripping, header alias normalization, and strict
           categorical `Type` validation (`L` / `M` / `H`).
        3. Excel / Spreadsheet Formula-Injection Sanitizer:
           Neutralizes CWE-1236 payloads (`=`, `+`, `-`, `@`, `\t`, `\r`, `\n`)
           on CSV export without corrupting legitimate numeric columns or
           mutating the caller's DataFrame.

BOUNDARY DESIGN (Zero Duplication):
    - On CSV inference uploads, corrupted sensor values (like `NaN`, `-5 Nm`,
      or `0 K`) are intentionally allowed through `validate_and_load_csv()` so
      `sensor_health.py` can tag only those bad rows as `SENSOR_FAULT` instead
      of discarding the entire uploaded batch.
    - Structural defects (wrong file type, >10 MB, >20,000 rows, missing
      columns, duplicate headers, invalid `Type`) fail fast right here.

INPUTS:
    - Single JSON dict (`validate_single_snapshot`)
    - CSV file path or raw uploaded `bytes` (`validate_and_load_csv`)
    - Output DataFrame (`sanitize_dataframe_for_csv_export`)

OUTPUTS:
    - Validated `AI4ISnapshotInput` model
    - Normalized `pd.DataFrame`
    - Formula-safe `pd.DataFrame` copy for CSV download/export

HOW TO TEST (from project root with .venv activated):
    pytest tests/test_validator.py -v
===============================================================================
"""

from dataclasses import dataclass
import io
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from src.config import load_config


# -----------------------------------------------------------------------------
# 1. EXPLICIT VALIDATION EXCEPTIONS (Mapped Cleanly to HTTP 400 / 413 / 422)
# -----------------------------------------------------------------------------

class DataValidationError(ValueError):
    """Base exception for structural schema or file validation failures."""


class PayloadTooLargeError(DataValidationError):
    """Raised when upload bytes or row count exceed config.yaml caps (HTTP 413)."""


class SchemaValidationError(DataValidationError):
    """Raised on corrupt CSV, binary file spoof, missing/duplicate cols, or bad types."""


# -----------------------------------------------------------------------------
# 2. CANONICAL SCHEMA CONSTANTS & CONFIGURATION
# -----------------------------------------------------------------------------

ALLOWED_MACHINE_TYPES = frozenset({"L", "M", "H"})

# Case-insensitive header aliases supporting UCI CSVs, ucimlrepo, and API snake_case
COLUMN_ALIASES: Dict[str, str] = {
    "udi": "UDI",
    "uid": "UDI",
    "product id": "Product ID",
    "product_id": "Product ID",
    "type": "Type",
    "machine_type": "Type",
    "air temperature": "Air temperature [K]",
    "air temperature [k]": "Air temperature [K]",
    "air_temp_k": "Air temperature [K]",
    "process temperature": "Process temperature [K]",
    "process temperature [k]": "Process temperature [K]",
    "process_temp_k": "Process temperature [K]",
    "rotational speed": "Rotational speed [rpm]",
    "rotational speed [rpm]": "Rotational speed [rpm]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque": "Torque [Nm]",
    "torque [nm]": "Torque [Nm]",
    "torque_nm": "Torque [Nm]",
    "tool wear": "Tool wear [min]",
    "tool wear [min]": "Tool wear [min]",
    "tool_wear_min": "Tool wear [min]",
    "machine failure": "Machine failure",
    "twf": "TWF",
    "hdf": "HDF",
    "pwf": "PWF",
    "osf": "OSF",
    "rnf": "RNF",
}

INFERENCE_REQUIRED_COLS: Tuple[str, ...] = (
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)

TRAINING_LABEL_COLS: Tuple[str, ...] = (
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
)

TRAINING_REQUIRED_COLS: Tuple[str, ...] = INFERENCE_REQUIRED_COLS + TRAINING_LABEL_COLS

# OWASP CWE-1236 characters that trigger formula execution in Excel / LibreOffice Calc
_FORMULA_TRIGGER_CHARS = ("=", "+", "-", "@", "\t", "\r", "\n")
_LEADING_FORMULA_CHARS = ("=", "+", "-", "@")
# Pure negative numbers (e.g. "-12.5") are safe data, whereas "-2+3" is a formula
_PLAIN_NEGATIVE_NUM_RE = re.compile(r"^-\d+(\.\d+)?$")


@dataclass(frozen=True)
class ValidatorConfig:
    """Validated upload & row caps loaded from config.yaml."""

    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MB (SEC-02)
    max_batch_rows: int = 20000

    def __post_init__(self) -> None:
        if self.max_upload_bytes < 1:
            raise ValueError("max_upload_bytes must be >= 1.")
        if self.max_batch_rows < 1:
            raise ValueError("max_batch_rows must be >= 1.")

    @classmethod
    def from_app_config(cls, cfg: Optional[Dict[str, Any]] = None) -> "ValidatorConfig":
        """Build ValidatorConfig directly from project config.yaml."""
        app_cfg = cfg if cfg is not None else load_config()
        ingest_cfg = app_cfg.get("ingestion", {})
        max_mb = float(ingest_cfg.get("max_upload_mb", 10))
        max_rows = int(ingest_cfg.get("max_batch_rows", 20000))
        return cls(
            max_upload_bytes=int(max_mb * 1024 * 1024),
            max_batch_rows=max_rows,
        )


# -----------------------------------------------------------------------------
# 3. SINGLE-SNAPSHOT PYDANTIC V2 SCHEMA (JSON API CONTRACT)
# -----------------------------------------------------------------------------

class AI4ISnapshotInput(BaseModel):
    """
    Strict Pydantic v2 contract for a single AI4I telemetry snapshot.

    Features:
        - `extra="forbid"` blocks unknown/injected fields (OWASP API3 mass-assignment).
        - Accepts both clean API snake_case (`air_temp_k`) and UCI headers
          (`Air temperature [K]`).
        - Blocks booleans, blank strings, NaN/Inf, and huge overflowing ints.
        - Physically out-of-bounds finite floats (e.g. `0.0 K`) pass schema check
          so `sensor_health.py` can classify them cleanly as `SENSOR_FAULT`.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        populate_by_name=True,
    )

    product_id: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("product_id", "Product ID"),
        max_length=64,
    )
    machine_type: str = Field(
        validation_alias=AliasChoices("machine_type", "Type", "type"),
    )
    air_temp_k: float = Field(
        validation_alias=AliasChoices("air_temp_k", "Air temperature [K]"),
    )
    process_temp_k: float = Field(
        validation_alias=AliasChoices("process_temp_k", "Process temperature [K]"),
    )
    rotational_speed_rpm: float = Field(
        validation_alias=AliasChoices("rotational_speed_rpm", "Rotational speed [rpm]"),
    )
    torque_nm: float = Field(
        validation_alias=AliasChoices("torque_nm", "Torque [Nm]"),
    )
    tool_wear_min: float = Field(
        validation_alias=AliasChoices("tool_wear_min", "Tool wear [min]"),
    )

    @field_validator("machine_type")
    @classmethod
    def _validate_machine_type(cls, value: str) -> str:
        normalized = value.upper()
        if normalized not in ALLOWED_MACHINE_TYPES:
            raise ValueError(
                f"machine_type must be one of {sorted(ALLOWED_MACHINE_TYPES)}; got {value!r}."
            )
        return normalized

    @field_validator(
        "air_temp_k",
        "process_temp_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
        mode="before",
    )
    @classmethod
    def _validate_finite_numeric(cls, value: Any) -> float:
        if value is None or isinstance(value, (bool, np.bool_)):
            raise ValueError("Sensor reading must be a finite number (None/bool rejected).")
        if isinstance(value, str) and value.strip() == "":
            raise ValueError("Sensor reading cannot be an empty string.")
        try:
            num = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid numeric sensor reading: {value!r}") from exc
        if not math.isfinite(num):
            raise ValueError("Sensor reading must be finite (NaN/Inf rejected).")
        return num

    def to_canonical_dict(self) -> Dict[str, Any]:
        """Convert validated snapshot into canonical UCI column keys for downstream stages."""
        out: Dict[str, Any] = {
            "Type": self.machine_type,
            "Air temperature [K]": self.air_temp_k,
            "Process temperature [K]": self.process_temp_k,
            "Rotational speed [rpm]": self.rotational_speed_rpm,
            "Torque [Nm]": self.torque_nm,
            "Tool wear [min]": self.tool_wear_min,
        }
        if self.product_id is not None:
            out["Product ID"] = self.product_id
        return out


def validate_single_snapshot(payload: Dict[str, Any]) -> AI4ISnapshotInput:
    """Validate a raw dict against AI4ISnapshotInput; raise SchemaValidationError on failure."""
    if not isinstance(payload, dict):
        raise SchemaValidationError("Snapshot payload must be a JSON object (dict).")
    try:
        return AI4ISnapshotInput.model_validate(payload)
    except ValidationError as exc:
        raise SchemaValidationError(f"Invalid snapshot payload: {exc}") from exc


# -----------------------------------------------------------------------------
# 4. SAFE CSV LOADER & STRUCTURAL VALIDATOR
# -----------------------------------------------------------------------------

def normalize_headers(df: pd.DataFrame) -> pd.DataFrame:
    """Strip BOM/whitespace, apply canonical column aliases, and block duplicate headers."""
    renamed: List[str] = []
    for raw_col in df.columns:
        cleaned = str(raw_col).replace("\ufeff", "").strip()
        renamed.append(COLUMN_ALIASES.get(cleaned.lower(), cleaned))

    out = df.copy()
    out.columns = renamed

    duplicates = out.columns[out.columns.duplicated()].tolist()
    if duplicates:
        raise SchemaValidationError(
            f"Duplicate columns detected after header normalization: {duplicates}"
        )
    return out


def _read_bounded_csv_bytes(
    source: Union[Path, str, bytes],
    max_bytes: int,
) -> bytes:
    """
    Read CSV payload safely with upfront size & binary-spoof checks.

    Why read bytes after stat():
        - A 500 MB file on disk is rejected in <1 ms via `stat().st_size`
          before allocating any RAM.
        - Scanning the first 4 KB for null bytes (`\\x00`) immediately rejects
          renamed binaries (.exe, .zip, .png, .xlsx) disguised as `.csv`.
    """
    if isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
        size = len(raw_bytes)
        if size == 0:
            raise SchemaValidationError("Uploaded CSV payload is empty (0 bytes).")
        if size > max_bytes:
            raise PayloadTooLargeError(
                f"CSV size ({size / (1024 * 1024):.2f} MB) exceeds limit "
                f"({max_bytes / (1024 * 1024):.2f} MB)."
            )
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise SchemaValidationError(f"CSV file not found or not a regular file: {path}")
        size = path.stat().st_size
        if size == 0:
            raise SchemaValidationError(f"CSV file is empty (0 bytes): {path}")
        if size > max_bytes:
            raise PayloadTooLargeError(
                f"CSV file size ({size / (1024 * 1024):.2f} MB) exceeds limit "
                f"({max_bytes / (1024 * 1024):.2f} MB)."
            )
        raw_bytes = path.read_bytes()
    else:
        raise SchemaValidationError(
            f"Unsupported CSV source type: {type(source).__name__}. Expected Path, str, or bytes."
        )

    # Reject binary files renamed to .csv (null bytes never appear in valid UTF-8 CSVs)
    if b"\x00" in raw_bytes[:4096]:
        raise SchemaValidationError(
            "Binary content detected (null bytes found). Upload a plain UTF-8 text CSV."
        )
    return raw_bytes


def validate_and_load_csv(
    source: Union[Path, str, bytes],
    val_cfg: Optional[ValidatorConfig] = None,
    mode: str = "inference",
    enforce_row_limit: bool = True,
) -> pd.DataFrame:
    """
    Safely load and structurally validate an AI4I CSV from disk or upload bytes.

    Args:
        source: Local Path/str or raw uploaded `bytes`.
        val_cfg: ValidatorConfig (defaults to values from `config.yaml`).
        mode: `"inference"` (requires 6 feature cols) or `"training"` (requires
              6 feature cols + 6 binary label cols).
        enforce_row_limit: If True, stops reading at `max_batch_rows + 1` to
              block oversized row floods without loading the entire file.
    """
    if mode not in {"inference", "training"}:
        raise ValueError(f"mode must be 'inference' or 'training', got {mode!r}.")

    cfg = val_cfg if val_cfg is not None else ValidatorConfig.from_app_config()
    raw_bytes = _read_bounded_csv_bytes(source, max_bytes=cfg.max_upload_bytes)

    # Bounded read: reading max_batch_rows + 1 detects row floods without OOM
    read_kwargs: Dict[str, Any] = {
        "encoding": "utf-8-sig",
        "low_memory": False,
    }
    if enforce_row_limit:
        read_kwargs["nrows"] = cfg.max_batch_rows + 1

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), **read_kwargs)
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
        ValueError,
    ) as exc:
        raise SchemaValidationError(f"Malformed or non-UTF8 CSV file: {exc}") from exc

    if len(df) == 0:
        raise SchemaValidationError("CSV contains headers only (0 data rows).")

    if enforce_row_limit and len(df) > cfg.max_batch_rows:
        raise PayloadTooLargeError(
            f"CSV exceeds maximum allowed batch size of {cfg.max_batch_rows:,} rows."
        )

    df = normalize_headers(df)

    # Verify required columns exist for the requested mode
    required = TRAINING_REQUIRED_COLS if mode == "training" else INFERENCE_REQUIRED_COLS
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise SchemaValidationError(
            f"Missing required columns for {mode!r} mode: {missing} | "
            f"Found: {list(df.columns)}"
        )

    # Strictly validate categorical `Type` column (catch NaN before .astype(str)!)
    raw_type = df["Type"]
    missing_type_count = int(raw_type.isna().sum())
    if missing_type_count > 0:
        raise SchemaValidationError(
            f"Column 'Type' contains {missing_type_count} missing value(s); "
            f"expected one of {sorted(ALLOWED_MACHINE_TYPES)}."
        )

    clean_type = raw_type.astype(str).str.strip().str.upper()
    invalid_types = sorted(set(clean_type.unique()) - ALLOWED_MACHINE_TYPES)
    if invalid_types:
        raise SchemaValidationError(
            f"Column 'Type' contains invalid values: {invalid_types[:5]}; "
            f"expected one of {sorted(ALLOWED_MACHINE_TYPES)}."
        )
    df["Type"] = clean_type

    # In training mode, verify all 6 binary label columns strictly contain 0 or 1
    if mode == "training":
        for label_col in TRAINING_LABEL_COLS:
            coerced = pd.to_numeric(df[label_col], errors="coerce")
            bad_mask = coerced.isna() | (~coerced.isin([0, 1]))
            bad_count = int(bad_mask.sum())
            if bad_count > 0:
                raise SchemaValidationError(
                    f"Training label column {label_col!r} has {bad_count} non-binary row(s) "
                    "(must be strictly 0 or 1)."
                )
            df[label_col] = coerced.astype(int)

    return df


# -----------------------------------------------------------------------------
# 5. CSV / EXCEL FORMULA-INJECTION SANITIZER (SRS SEC-03 / CWE-1236)
# -----------------------------------------------------------------------------

def sanitize_csv_cell(value: Any) -> Any:
    """
    Neutralize spreadsheet formula-injection payloads before CSV export.

    Rules:
        - None, pd.NA, booleans, and numeric types pass through untouched.
        - Pure negative numeric strings like `"-12.5"` pass through untouched.
        - Any string starting with `=`, `+`, `-`, `@`, `\\t`, `\\r`, `\\n` (or
          whitespace hiding one of `=`, `+`, `-`, `@`) is prefixed with `'` so
          Excel/LibreOffice treats it strictly as inert text.
    """
    if (
        value is None
        or value is pd.NA
        or isinstance(value, (bool, int, float, np.number, np.bool_))
    ):
        return value

    text = value if isinstance(value, str) else str(value)
    if text == "":
        return text

    stripped = text.lstrip(" \t\r\n")
    starts_dangerous = (
        text[0] in _FORMULA_TRIGGER_CHARS
        or (len(stripped) > 0 and stripped[0] in _LEADING_FORMULA_CHARS)
    )
    if not starts_dangerous:
        return text

    # Keep plain negative numbers (e.g. "-42.5") clean while blocking "-2+3" / "-CMD|..."
    if text[0] == "-" and _PLAIN_NEGATIVE_NUM_RE.match(text):
        return text

    return "'" + text


def sanitize_dataframe_for_csv_export(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a formula-safe copy of `df` ready for `.to_csv()` download/export.

    Performance & Safety:
        - Never mutates the original DataFrame.
        - Sanitizes column headers as well as string/object/categorical columns.
        - Skips pure numeric columns completely so large exports stay fast.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    safe_df = df.copy()
    safe_df.columns = [sanitize_csv_cell(col) for col in safe_df.columns]

    for col in safe_df.columns:
        series = safe_df[col]
        if (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):
            safe_df[col] = series.map(sanitize_csv_cell)

    return safe_df