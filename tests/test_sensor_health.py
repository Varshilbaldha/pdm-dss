"""
===============================================================================
FILE: tests/test_sensor_health.py
PHASE: Phase 2 — Step 1 Deploy-Level Verification Suite (SRS TC-HLTH-01)
===============================================================================

PURPOSE (What this file verifies):
    End-to-end automated pytest suite proving correctness, security, load
    control, concurrency safety, and performance of `src/data/sensor_health.py`:
        1. Healthy snapshot -> OK (`is_ml_eligible=True`)
        2. Dead all-zero wire -> SENSOR_FAULT (never Normal)
        3. Switched-off machine (RPM=0, Torque=0, valid temps) -> IDLE
        4. Edge-case corrupt inputs: NaN, +/-Inf, "NaN", "ERR", None, pd.NA,
           Python `bool`, NumPy `np.bool_`, huge `10**400` OverflowError
        5. Thermal inversion (`Process temp < Air temp`) -> THERMAL_INVERSION
        6. True immutability of `SensorHealthConfig.bounds` (race-safe)
        7. Load management: batch > `max_batch_rows` raises `BatchLoadLimitError`,
           while `evaluate_dataframe_in_chunks()` processes safely
        8. Live `ThreadSafeStreamHealthGate`:
           - Detects stuck sensor & ADC clipping across sliding windows
           - Enforces per-machine sliding 1-sec rate limit (`StreamRateLimitError`)
           - Enforces `max_tracked_machines` LRU eviction (anti-memory DoS)
           - Survives concurrent multi-threaded ingestion with zero race errors
        9. Real 10,000-row UCI AI4I 2020 dataset -> 0 false positives AND
           executes well under 250 ms (verifies C-vectorized fast path)

HOW TO RUN (from project root with .venv activated):
    pytest tests/test_sensor_health.py -v
===============================================================================
"""

from concurrent.futures import ThreadPoolExecutor
import math
import time
import numpy as np
import pandas as pd
import pytest

from src.config import load_config, resolve_project_path
from src.data.sensor_health import (
    BatchLoadLimitError,
    HealthFlag,
    HealthGateStatus,
    SensorHealthConfig,
    StreamRateLimitError,
    ThreadSafeStreamHealthGate,
    check_single_row_health,
    evaluate_batch_health,
    evaluate_dataframe_in_chunks,
)


@pytest.fixture
def gate_cfg() -> SensorHealthConfig:
    """Load real physical bounds and load caps directly from config.yaml."""
    return SensorHealthConfig.from_app_config(load_config())


def _valid_row(rpm: float = 1551.0, torque: float = 42.8) -> dict:
    """Return a clean, representative AI4I 2020 operating snapshot."""
    return {
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": 12.0,
    }


# -----------------------------------------------------------------------------
# 1. SINGLE-ROW CORRECTNESS & EDGE-CASE TESTS
# -----------------------------------------------------------------------------

def test_healthy_single_row_passes(gate_cfg: SensorHealthConfig) -> None:
    result = check_single_row_health(_valid_row(), gate_cfg)
    assert result.status == HealthGateStatus.OK
    assert result.quality_flag == 0
    assert result.is_ml_eligible is True


def test_disconnected_all_zero_wire_is_sensor_fault(gate_cfg: SensorHealthConfig) -> None:
    dead_wire = {col: 0.0 for col in gate_cfg.bounds}
    result = check_single_row_health(dead_wire, gate_cfg)
    assert result.status == HealthGateStatus.SENSOR_FAULT
    assert (result.quality_flag & HealthFlag.OUT_OF_BOUNDS) == HealthFlag.OUT_OF_BOUNDS
    assert result.is_ml_eligible is False


def test_switched_off_machine_is_idle_not_fault(gate_cfg: SensorHealthConfig) -> None:
    result = check_single_row_health(_valid_row(rpm=0.0, torque=0.0), gate_cfg)
    assert result.status == HealthGateStatus.IDLE
    assert result.quality_flag == 0
    assert result.is_ml_eligible is False


@pytest.mark.parametrize(
    "bad_value, expected_flag",
    [
        (float("nan"), HealthFlag.NAN_OR_INF),
        (float("inf"), HealthFlag.NAN_OR_INF),
        (-math.inf, HealthFlag.NAN_OR_INF),
        ("NaN", HealthFlag.NAN_OR_INF),
        ("-Infinity", HealthFlag.NAN_OR_INF),
        ("SENSOR_ERR", HealthFlag.MISSING_OR_NON_NUMERIC),
        ("", HealthFlag.MISSING_OR_NON_NUMERIC),
        (None, HealthFlag.MISSING_OR_NON_NUMERIC),
        (pd.NA, HealthFlag.MISSING_OR_NON_NUMERIC),
        (True, HealthFlag.MISSING_OR_NON_NUMERIC),       # Python bool trap
        (np.bool_(False), HealthFlag.MISSING_OR_NON_NUMERIC),  # NumPy bool_ trap
        (-5.0, HealthFlag.OUT_OF_BOUNDS),
        (10**400, HealthFlag.OUT_OF_BOUNDS),             # OverflowError trap
    ],
)
def test_corrupted_single_values_blocked(
    gate_cfg: SensorHealthConfig, bad_value, expected_flag: HealthFlag
) -> None:
    row = _valid_row()
    row["Torque [Nm]"] = bad_value
    result = check_single_row_health(row, gate_cfg)
    assert result.status == HealthGateStatus.SENSOR_FAULT
    assert (result.quality_flag & expected_flag) == expected_flag
    assert result.is_ml_eligible is False


def test_thermal_inversion_flagged(gate_cfg: SensorHealthConfig) -> None:
    row = _valid_row()
    row["Air temperature [K]"] = 310.0
    row["Process temperature [K]"] = 300.0
    result = check_single_row_health(row, gate_cfg)
    assert result.status == HealthGateStatus.SENSOR_FAULT
    assert (result.quality_flag & HealthFlag.THERMAL_INVERSION) == HealthFlag.THERMAL_INVERSION


def test_config_bounds_truly_immutable(gate_cfg: SensorHealthConfig) -> None:
    """Mutating bounds at runtime must raise TypeError (prevents cross-thread races)."""
    with pytest.raises(TypeError):
        gate_cfg.bounds["Torque [Nm]"] = (0.0, 99999.0)  # type: ignore[index]


# -----------------------------------------------------------------------------
# 2. BATCH VECTORIZATION, NULLABLE DTYPES & LOAD-MANAGEMENT TESTS
# -----------------------------------------------------------------------------

def test_batch_handles_nullable_pandas_dtypes_and_mixed_objects(
    gate_cfg: SensorHealthConfig,
) -> None:
    df = pd.DataFrame(
        {
            "Air temperature [K]": pd.Series([298.1, 298.2, pd.NA], dtype="Float64"),
            "Process temperature [K]": [308.5, 308.6, 308.7],
            "Rotational speed [rpm]": [1500.0, True, 1520.0],  # Embedded bool
            "Torque [Nm]": [40.0, 41.0, "BAD_VAL"],            # Embedded string
            "Tool wear [min]": [10.0, 11.0, 12.0],
        }
    )
    report = evaluate_batch_health(df, gate_cfg, enable_stream_checks=False)
    assert report.summary["ok_rows"] == 1
    assert report.summary["sensor_fault_rows"] == 2
    assert (int(report.row_flags.iloc[1]) & HealthFlag.MISSING_OR_NON_NUMERIC) != 0
    assert (int(report.row_flags.iloc[2]) & HealthFlag.NAN_OR_INF) != 0


def test_batch_load_limit_blocks_oversized_payload(gate_cfg: SensorHealthConfig) -> None:
    tight_cfg = SensorHealthConfig(bounds=dict(gate_cfg.bounds), max_batch_rows=50)
    df = pd.DataFrame([_valid_row(rpm=1500 + i, torque=40 + i * 0.1) for i in range(60)])

    with pytest.raises(BatchLoadLimitError):
        evaluate_batch_health(df, tight_cfg)

    # Chunked generator handles the exact same DataFrame cleanly under the cap
    chunks = list(evaluate_dataframe_in_chunks(df, tight_cfg, chunk_size=25))
    assert len(chunks) == 3
    assert sum(c.summary["ok_rows"] for c in chunks) == 60


def test_stream_stuck_sensor_and_rail_clipping_in_batch(
    gate_cfg: SensorHealthConfig,
) -> None:
    # Stuck RPM (zero variance across 12 active rows)
    stuck_df = pd.DataFrame([_valid_row(rpm=1500.0, torque=40.0 + i * 0.5) for i in range(12)])
    stuck_report = evaluate_batch_health(stuck_df, gate_cfg)
    assert (stuck_report.stream_flag & HealthFlag.STUCK_SENSOR) == HealthFlag.STUCK_SENSOR
    assert stuck_report.summary["sensor_fault_rows"] == 12

    # ADC rail clipping (2 of 20 rows >= 99% of 200 Nm upper rail)
    clip_df = pd.DataFrame(
        [
            _valid_row(rpm=1450.0 + i * 5.0, torque=199.0 if i < 2 else 35.0 + i * 0.8)
            for i in range(20)
        ]
    )
    clip_report = evaluate_batch_health(clip_df, gate_cfg)
    assert (clip_report.stream_flag & HealthFlag.RAIL_CLIPPING) == HealthFlag.RAIL_CLIPPING
    assert clip_report.summary["sensor_fault_rows"] == 20


# -----------------------------------------------------------------------------
# 3. CONCURRENCY, RATE-LIMIT & LRU MEMORY-BOUND TESTS
# -----------------------------------------------------------------------------

def test_live_stream_rate_limit_and_stuck_detection(gate_cfg: SensorHealthConfig) -> None:
    fake_now = [100.0]
    gate = ThreadSafeStreamHealthGate(
        gate_cfg=gate_cfg,
        window_size=12,
        max_events_per_sec=3,
        clock=lambda: fake_now[0],
    )

    # 3 events inside the same second succeed; 4th triggers flood protection
    for i in range(3):
        res = gate.ingest("M-01", _valid_row(rpm=1500.0 + i * 10, torque=40.0 + i))
        assert res.status == HealthGateStatus.OK
    with pytest.raises(StreamRateLimitError):
        gate.ingest("M-01", _valid_row(rpm=1540.0, torque=44.0))

    # Advance deterministic clock beyond 1-second window -> allowed again
    gate.reset_machine("M-01")
    for i in range(10):
        fake_now[0] += 0.5  # 2 events/sec (under limit)
        res = gate.ingest("M-01", _valid_row(rpm=1500.0, torque=40.0 + i * 0.5))
    # By the 10th consecutive frozen RPM reading, live gate flags STUCK_SENSOR
    assert res.status == HealthGateStatus.SENSOR_FAULT
    assert (res.quality_flag & HealthFlag.STUCK_SENSOR) == HealthFlag.STUCK_SENSOR


def test_live_stream_lru_eviction_caps_memory(gate_cfg: SensorHealthConfig) -> None:
    gate = ThreadSafeStreamHealthGate(
        gate_cfg=gate_cfg,
        window_size=10,
        max_tracked_machines=5,
        max_events_per_sec=None,
    )
    for i in range(15):
        res = gate.ingest(f"SPOOF-MACHINE-{i}", _valid_row(rpm=1500 + i, torque=40 + i))
        assert res.status == HealthGateStatus.OK

    stats = gate.stats()
    assert stats["tracked_machines"] == 5
    assert stats["evicted_machines_total"] == 10


def test_live_stream_concurrent_multithreaded_safety(gate_cfg: SensorHealthConfig) -> None:
    """Simulate 8 concurrent threads ingesting 200 readings across 4 machines."""
    gate = ThreadSafeStreamHealthGate(
        gate_cfg=gate_cfg,
        window_size=15,
        max_tracked_machines=50,
        max_events_per_sec=None,
    )

    def worker(idx: int) -> HealthGateStatus:
        machine_id = f"CNC-{idx % 4}"
        res = gate.ingest(machine_id, _valid_row(rpm=1400.0 + idx, torque=35.0 + (idx % 20)))
        return res.status

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(200)))

    assert all(status == HealthGateStatus.OK for status in results)
    assert gate.stats()["tracked_machines"] == 4


# -----------------------------------------------------------------------------
# 4. REAL UCI AI4I 2020 INTEGRATION & SPEED BENCHMARK
# -----------------------------------------------------------------------------

def test_real_ai4i_dataset_zero_false_positives_and_fast_runtime(
    gate_cfg: SensorHealthConfig,
) -> None:
    cfg = load_config()
    csv_path = resolve_project_path(cfg["modules"]["ai4i"]["raw_csv_path"])
    if not csv_path.exists():
        pytest.skip("Cached ai4i2020.csv not present locally.")

    df = pd.read_csv(csv_path)

    t0 = time.perf_counter()
    report = evaluate_batch_health(df, gate_cfg)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert report.summary["total_rows"] == 10000
    assert report.summary["sensor_fault_rows"] == 0
    assert report.summary["idle_rows"] == 0
    assert report.summary["ok_rows"] == 10000
    # C-vectorized fast path should score 10,000 rows well under 250 ms
    assert elapsed_ms < 250.0, f"Batch health gate too slow: {elapsed_ms:.1f} ms"