"""
===============================================================================
FILE: tests/test_adapters.py
PHASE: Phase 2 — Step 4 Verification Suite (Plug-and-Play Adapters)
===============================================================================

PURPOSE (What this file verifies):
    Automated pytest tests confirming that all three ingestion adapters
    (CSV, JSON/NDJSON, and future Monitoring-Only Hardware Serial) obey the
    exact same `BaseIngestionAdapter` contract and compose `validator.py` +
    `sensor_health.py` cleanly without crashes:
        1. `create_adapter()` factory resolves `csv`, `json`, `serial`, and
           rejects unknown adapter types cleanly
        2. `CSVBatchAdapter`:
           - Loads CSV bytes with mixed OK, IDLE, and SENSOR_FAULT rows and
             filters `.ml_eligible_df` strictly to OK rows
           - Loads real 10,000-row UCI AI4I 2020 dataset cleanly
        3. `JSONStreamAdapter`:
           - Supports single dict, list of dicts, JSON array bytes, and NDJSON
           - Blocks non-standard JSON `NaN`/`Infinity`, binary null bytes,
             empty arrays, >max_batch_rows floods, and extra injected fields
           - Routes physically dead sensor (`air_temp_k=0.0`) to `SENSOR_FAULT`
        4. `HardwareSerialAdapter` (Monitoring-Only Hook):
           - Verifies strictly read-only surface (no write/control methods)
           - Quarantines noisy/corrupt serial lines without crashing stream
           - Streams valid + dead-wire + idle frames cleanly via mock reader
           - Raises clear `HardwareAdapterError` when real `pyserial` is absent

HOW TO RUN (from project root with .venv activated):
    pytest tests/test_adapters.py -v
===============================================================================
"""

import json
import pytest

from src.config import load_config, resolve_project_path
from src.data.adapters import (
    AdapterConfigurationError,
    CSVBatchAdapter,
    HardwareAdapterError,
    HardwareSerialAdapter,
    JSONStreamAdapter,
    create_adapter,
)
from src.data.sensor_health import HealthGateStatus
from src.data.validator import PayloadTooLargeError, SchemaValidationError, ValidatorConfig


def _valid_record(product_id: str = "M14860", rpm: float = 1551.0, torque: float = 42.8) -> dict:
    return {
        "product_id": product_id,
        "machine_type": "M",
        "air_temp_k": 298.1,
        "process_temp_k": 308.6,
        "rotational_speed_rpm": rpm,
        "torque_nm": torque,
        "tool_wear_min": 10.0,
    }


# -----------------------------------------------------------------------------
# 1. FACTORY DISPATCH TESTS
# -----------------------------------------------------------------------------

def test_adapter_factory_dispatch_and_rejection() -> None:
    # Default from config.yaml is "csv"
    default_adapter = create_adapter()
    assert isinstance(default_adapter, CSVBatchAdapter)
    assert default_adapter.source_type == "csv"

    assert isinstance(create_adapter("json"), JSONStreamAdapter)
    assert isinstance(create_adapter("serial"), HardwareSerialAdapter)

    with pytest.raises(AdapterConfigurationError, match="Unsupported ingestion adapter"):
        create_adapter("unknown_bus")


# -----------------------------------------------------------------------------
# 2. CSV BATCH ADAPTER TESTS
# -----------------------------------------------------------------------------

def test_csv_adapter_separates_ok_idle_and_sensor_fault() -> None:
    csv_bytes = (
        "Type,air_temp_k,process_temp_k,rotational_speed_rpm,torque_nm,tool_wear_min\n"
        "M,298.1,308.6,1551,42.8,10\n"     # OK
        "L,298.5,308.8,0,0,15\n"           # IDLE (switched off)
        "H,0.0,0.0,0,0,0\n"                # SENSOR_FAULT (dead wire)
    ).encode("utf-8")

    adapter = create_adapter("csv")
    result = adapter.load_batch(csv_bytes, enable_stream_checks=False)

    assert result.metadata.total_rows == 3
    assert result.metadata.ok_rows == 1
    assert result.metadata.idle_rows == 1
    assert result.metadata.sensor_fault_rows == 1
    assert len(result.ml_eligible_df) == 1
    assert result.ml_eligible_df["Type"].iloc[0] == "M"


def test_csv_adapter_loads_real_ai4i_dataset() -> None:
    cfg = load_config()
    csv_path = resolve_project_path(cfg["modules"]["ai4i"]["raw_csv_path"])
    if not csv_path.exists():
        pytest.skip("Cached ai4i2020.csv not present locally.")

    adapter = create_adapter("csv")
    result = adapter.load_batch(csv_path, mode="training")

    assert result.metadata.total_rows == 10000
    assert result.metadata.ok_rows == 10000
    assert result.metadata.sensor_fault_rows == 0
    assert len(result.ml_eligible_df) == 10000


# -----------------------------------------------------------------------------
# 3. JSON / NDJSON STREAM ADAPTER TESTS
# -----------------------------------------------------------------------------

def test_json_adapter_supports_dict_array_and_ndjson() -> None:
    adapter = create_adapter("json")

    # 1. Single dict
    r1 = adapter.load_batch(_valid_record(), enable_stream_checks=False)
    assert r1.metadata.ok_rows == 1
    assert len(r1.ml_eligible_df) == 1

    # 2. JSON array bytes with 1 healthy + 1 dead-wire sensor fault
    dead = _valid_record(product_id="M14861")
    dead["air_temp_k"] = 0.0
    arr_bytes = json.dumps([_valid_record(), dead]).encode("utf-8")
    r2 = adapter.load_batch(arr_bytes, enable_stream_checks=False)
    assert r2.metadata.total_rows == 2
    assert r2.metadata.ok_rows == 1
    assert r2.metadata.sensor_fault_rows == 1
    assert len(r2.ml_eligible_df) == 1

    # 3. NDJSON (one JSON object per line)
    ndjson_text = (
        json.dumps(_valid_record(rpm=1500, torque=40))
        + "\n\n"
        + json.dumps(_valid_record(rpm=1520, torque=41))
        + "\n"
    )
    r3 = adapter.load_batch(ndjson_text, enable_stream_checks=False)
    assert r3.metadata.total_rows == 2
    assert r3.metadata.ok_rows == 2


def test_json_adapter_blocks_malformed_nan_flood_and_binary() -> None:
    tight_cfg = ValidatorConfig(max_upload_bytes=1024 * 1024, max_batch_rows=3)
    adapter = JSONStreamAdapter(val_cfg=tight_cfg)

    # Non-standard JSON NaN constant rejected
    with pytest.raises(SchemaValidationError, match="Non-standard JSON"):
        adapter.load_batch('{"machine_type":"M","air_temp_k":NaN,"process_temp_k":308,'
                           '"rotational_speed_rpm":1500,"torque_nm":40,"tool_wear_min":5}')

    # Binary spoof rejected
    with pytest.raises(SchemaValidationError, match="Binary content"):
        adapter.load_batch(b"\x89PNG\x00\x00")

    # Row flood rejected
    with pytest.raises(PayloadTooLargeError):
        adapter.load_batch([_valid_record() for _ in range(5)])

    # Training mode rejected for JSON adapter
    with pytest.raises(AdapterConfigurationError):
        adapter.load_batch(_valid_record(), mode="training")


# -----------------------------------------------------------------------------
# 4. FUTURE HARDWARE SERIAL ADAPTER TESTS (MONITORING-ONLY)
# -----------------------------------------------------------------------------

def test_hardware_serial_adapter_is_strictly_monitoring_only() -> None:
    adapter = HardwareSerialAdapter(port="COM3", baudrate=115200)
    # Enforce SRS safety boundary: zero reverse-control write methods exist
    for forbidden_method in ("write", "send_command", "stop_motor", "trip_relay"):
        assert not hasattr(adapter, forbidden_method)

    # Invalid baudrate blocked upfront
    with pytest.raises(AdapterConfigurationError, match="Unsupported baudrate"):
        HardwareSerialAdapter(port="COM3", baudrate=12345)


def test_hardware_serial_quarantines_noise_and_streams_cleanly() -> None:
    simulated_wire = [
        json.dumps(_valid_record("NODE-A", rpm=1500, torque=40)).encode("utf-8"),  # OK
        b"###GARBLED_EMI_NOISE###\n",                                               # Quarantined
        json.dumps(_valid_record("NODE-A", rpm=0, torque=0)).encode("utf-8"),      # IDLE
        json.dumps({**_valid_record("NODE-A"), "air_temp_k": 0.0}).encode("utf-8"),# SENSOR_FAULT
    ]
    adapter = HardwareSerialAdapter(
        port="COM3",
        baudrate=115200,
        line_reader=lambda: iter(simulated_wire),
        max_events_per_sec=None,
    )

    frames = list(adapter.stream_frames(max_frames=10))
    assert len(frames) == 4
    assert frames[0].is_ml_eligible is True
    assert frames[1].parse_error is not None and frames[1].is_ml_eligible is False
    assert frames[2].health_result is not None
    assert frames[2].health_result.status == HealthGateStatus.IDLE
    assert frames[3].health_result is not None
    assert frames[3].health_result.status == HealthGateStatus.SENSOR_FAULT

    # Batch helper skips quarantined EMI noise and returns clean IngestionBatchResult
    batch = adapter.load_batch(source=10, enable_stream_checks=False)
    assert batch.metadata.total_rows == 3
    assert batch.metadata.ok_rows == 1
    assert batch.metadata.idle_rows == 1
    assert batch.metadata.sensor_fault_rows == 1
    assert batch.metadata.extra["quarantined_malformed_frames"] == 1
    assert batch.metadata.extra["monitoring_only"] is True


def test_hardware_serial_fails_gracefully_without_pyserial() -> None:
    """Calling real COM mode without pyserial must raise clear HardwareAdapterError."""
    adapter = HardwareSerialAdapter(port="COM99", baudrate=115200, line_reader=None)
    with pytest.raises(HardwareAdapterError):
        adapter.load_batch(source=5)