"""
===============================================================================
FILE: tests/test_validator.py
PHASE: Phase 2 — Step 2 Verification Suite (SRS FR-01, SEC-02, SEC-03)
===============================================================================

PURPOSE (What this file verifies):
    Automated pytest tests covering every normal path, security defense, and
    edge case in `src/data/validator.py`:
        1. Single snapshot Pydantic v2 validation:
           - Accepts both snake_case API keys and canonical UCI headers
           - Normalizes lowercase `type` ("m" -> "M")
           - Blocks unknown/extra fields (`extra="forbid"`)
           - Blocks `bool`, `NaN`, `Inf`, empty string, invalid `Type`, huge int
           - Allows finite out-of-bounds floats (`0.0 K`) so `sensor_health.py`
             can cleanly classify them as `SENSOR_FAULT`
        2. Safe CSV loading:
           - Blocks 0-byte files, >max_bytes files, >max_batch_rows files
           - Blocks fake binary files (.exe/.png renamed to .csv via null bytes)
           - Blocks duplicate normalized headers (`UID` + `UDI`) and invalid `Type`
           - Strips Excel UTF-8 BOM and maps snake_case/UCI headers cleanly
           - Loads real 10,000-row UCI AI4I 2020 dataset cleanly in training mode
        3. CSV Formula-Injection Sanitizer (CWE-1236):
           - Neutralizes `=`, `+`, `-2+3`, `@`, `\t`, `\r`, `\n`, and padded `  =1+1`
           - Preserves pure negative numbers (`-12.5` and `"-12.5"`), `None`, `NaN`
           - Sanitizes malicious column headers and never mutates original DataFrame

HOW TO RUN (from project root with .venv activated):
    pytest tests/test_validator.py -v
===============================================================================
"""

import math
import numpy as np
import pandas as pd
import pytest

from src.config import load_config, resolve_project_path
from src.data.validator import (
    PayloadTooLargeError,
    SchemaValidationError,
    ValidatorConfig,
    sanitize_csv_cell,
    sanitize_dataframe_for_csv_export,
    validate_and_load_csv,
    validate_single_snapshot,
)


def _valid_api_payload() -> dict:
    return {
        "product_id": "M14860",
        "machine_type": "m",
        "air_temp_k": 298.1,
        "process_temp_k": 308.6,
        "rotational_speed_rpm": 1551.0,
        "torque_nm": 42.8,
        "tool_wear_min": 0.0,
    }


# -----------------------------------------------------------------------------
# 1. SINGLE JSON SNAPSHOT SCHEMA TESTS
# -----------------------------------------------------------------------------

def test_snapshot_accepts_snake_case_and_uci_headers() -> None:
    snap_api = validate_single_snapshot(_valid_api_payload())
    assert snap_api.machine_type == "M"
    canonical = snap_api.to_canonical_dict()
    assert canonical["Air temperature [K]"] == 298.1
    assert canonical["Product ID"] == "M14860"

    uci_payload = {
        "Product ID": "L47181",
        "Type": "L",
        "Air temperature [K]": 298.2,
        "Process temperature [K]": 308.7,
        "Rotational speed [rpm]": 1408,
        "Torque [Nm]": 46.3,
        "Tool wear [min]": 3,
    }
    snap_uci = validate_single_snapshot(uci_payload)
    assert snap_uci.machine_type == "L"
    assert snap_uci.rotational_speed_rpm == 1408.0


def test_snapshot_rejects_extra_injected_fields() -> None:
    payload = _valid_api_payload()
    payload["is_admin"] = True  # Mass-assignment / unexpected key
    with pytest.raises(SchemaValidationError):
        validate_single_snapshot(payload)


@pytest.mark.parametrize(
    "field_name, bad_val",
    [
        ("machine_type", "XL"),
        ("air_temp_k", True),
        ("torque_nm", float("nan")),
        ("torque_nm", math.inf),
        ("torque_nm", ""),
        ("torque_nm", "ERR"),
        ("torque_nm", 10**400),
    ],
)
def test_snapshot_rejects_invalid_types_and_values(field_name: str, bad_val) -> None:
    payload = _valid_api_payload()
    payload[field_name] = bad_val
    with pytest.raises(SchemaValidationError):
        validate_single_snapshot(payload)


def test_snapshot_allows_finite_out_of_bounds_for_sensor_health_gate() -> None:
    """Dead sensor (0.0 K) is structurally valid JSON -> routed to sensor_health.py."""
    payload = _valid_api_payload()
    payload["air_temp_k"] = 0.0
    snap = validate_single_snapshot(payload)
    assert snap.air_temp_k == 0.0


# -----------------------------------------------------------------------------
# 2. SAFE CSV LOADING & DOS DEFENSE TESTS
# -----------------------------------------------------------------------------

def test_csv_blocks_oversized_bytes_and_row_flood() -> None:
    small_cfg = ValidatorConfig(max_upload_bytes=200, max_batch_rows=5)

    # Byte-limit test
    huge_bytes = b"A" * 250
    with pytest.raises(PayloadTooLargeError):
        validate_and_load_csv(huge_bytes, val_cfg=small_cfg)

    # Row-limit test (under byte cap, over 5-row cap -> caught via nrows+1)
    row_cfg = ValidatorConfig(max_upload_bytes=1024 * 1024, max_batch_rows=5)
    header = "Type,air_temp_k,process_temp_k,rotational_speed_rpm,torque_nm,tool_wear_min\n"
    body = "M,298.1,308.6,1551,42.8,10\n" * 8
    with pytest.raises(PayloadTooLargeError):
        validate_and_load_csv((header + body).encode("utf-8"), val_cfg=row_cfg)


def test_csv_blocks_binary_spoof_empty_and_bad_headers() -> None:
    # Fake binary file renamed to .csv
    with pytest.raises(SchemaValidationError, match="Binary content"):
        validate_and_load_csv(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    # Empty 0-byte payload
    with pytest.raises(SchemaValidationError, match="empty"):
        validate_and_load_csv(b"")

    # Header-only CSV (0 data rows)
    header_only = b"Type,air_temp_k,process_temp_k,rotational_speed_rpm,torque_nm,tool_wear_min\n"
    with pytest.raises(SchemaValidationError, match="0 data rows"):
        validate_and_load_csv(header_only)

    # Duplicate columns after alias normalization (UID + UDI)
    dup_csv = (
        b"UID,UDI,Type,air_temp_k,process_temp_k,rotational_speed_rpm,torque_nm,tool_wear_min\n"
        b"1,1,M,298.1,308.6,1551,42.8,10\n"
    )
    with pytest.raises(SchemaValidationError, match="Duplicate columns"):
        validate_and_load_csv(dup_csv)


def test_csv_handles_bom_aliases_and_rejects_bad_type() -> None:
    # Valid CSV with Excel UTF-8 BOM and mixed lowercase Type
    good_csv = (
        "\ufeffType,air_temp_k,process_temp_k,rotational_speed_rpm,torque_nm,tool_wear_min\n"
        " l ,298.1,308.6,1551,42.8,10\n"
        "h,299.0,309.1,1600,38.0,20\n"
    ).encode("utf-8")
    df = validate_and_load_csv(good_csv, mode="inference")
    assert list(df["Type"]) == ["L", "H"]
    assert "Air temperature [K]" in df.columns

    # Missing Type (NaN) must fail cleanly instead of turning into "NAN"
    missing_type_csv = (
        b"Type,air_temp_k,process_temp_k,rotational_speed_rpm,torque_nm,tool_wear_min\n"
        b",298.1,308.6,1551,42.8,10\n"
    )
    with pytest.raises(SchemaValidationError, match="missing value"):
        validate_and_load_csv(missing_type_csv, mode="inference")


def test_csv_loads_real_ai4i_dataset_in_training_mode() -> None:
    cfg = load_config()
    csv_path = resolve_project_path(cfg["modules"]["ai4i"]["raw_csv_path"])
    if not csv_path.exists():
        pytest.skip("Cached ai4i2020.csv not present locally.")

    df = validate_and_load_csv(csv_path, mode="training")
    assert len(df) == 10000
    assert set(df["Type"].unique()) == {"L", "M", "H"}
    assert set(df["Machine failure"].unique()) == {0, 1}


# -----------------------------------------------------------------------------
# 3. EXCEL / CSV FORMULA-INJECTION SANITIZER TESTS (CWE-1236 / SEC-03)
# -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw_val, expected",
    [
        ("=CMD|' /C calc'!A0", "'=CMD|' /C calc'!A0"),
        ("+1+1", "'+1+1"),
        ("-2+3+cmd|' /C calc'!A0", "'-2+3+cmd|' /C calc'!A0"),
        ("@SUM(1+1)", "'@SUM(1+1)"),
        ("\t=1+1", "'\t=1+1"),
        ("\r=1+1", "'\r=1+1"),
        ("\n=1+1", "'\n=1+1"),
        ("   =HYPERLINK(\"http://evil\")", "'   =HYPERLINK(\"http://evil\")"),
        ("-12.5", "-12.5"),       # Plain negative numeric string preserved
        (-12.5, -12.5),           # Native float preserved
        ("M14860", "M14860"),     # Safe ID untouched
        (None, None),             # None untouched
        ("", ""),                 # Empty string untouched
    ],
)
def test_sanitize_csv_cell_cases(raw_val, expected) -> None:
    assert sanitize_csv_cell(raw_val) == expected


def test_sanitize_dataframe_preserves_original_and_cleans_headers() -> None:
    raw_df = pd.DataFrame(
        {
            "Product ID": ["M14860", "=CMD|' /C calc'!A0", None],
            "=EvilHeader": ["normal", "+SUM(A1:A2)", "  @EXEC"],
            "Score": [-0.5, 0.92, np.nan],
        }
    )
    original_snapshot = raw_df["Product ID"].tolist()

    safe_df = sanitize_dataframe_for_csv_export(raw_df)

    # Caller's original DataFrame must NOT be mutated
    assert raw_df["Product ID"].tolist() == original_snapshot
    # Malicious header & cells neutralized
    assert "'=EvilHeader" in safe_df.columns
    assert safe_df["Product ID"].iloc[1] == "'=CMD|' /C calc'!A0"
    assert safe_df["'=EvilHeader"].iloc[1] == "'+SUM(A1:A2)"
    assert safe_df["'=EvilHeader"].iloc[2] == "'  @EXEC"
    # Numeric column untouched (including negative float & NaN)
    assert safe_df["Score"].iloc[0] == -0.5
    assert math.isnan(safe_df["Score"].iloc[2])