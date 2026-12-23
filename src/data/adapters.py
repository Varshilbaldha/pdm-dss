"""
===============================================================================
FILE: src/data/adapters.py
PHASE: Phase 2 — Step 4 (Plug-and-Play Ingestion Adapters & Hardware Hook)
SRS ALIGNMENT: FR-01/FR-02 (Unified Ingestion), Option B+ Plug-and-Play
               Architecture, SEC-02 (Payload Caps), Monitoring-Only Boundary
===============================================================================

PURPOSE (What this file does):
    Decouples downstream ML pipelines, FastAPI endpoints, and Streamlit UI from
    the physical data source via a strict abstract interface
    (`BaseIngestionAdapter`). Switching from CSV snapshots to JSON streams or
    future hardware sensors requires ZERO changes to ML/feature/UI code:
        1. `CSVBatchAdapter`:
           Composes `validate_and_load_csv()` + `evaluate_batch_health()` to
           produce a verified `IngestionBatchResult` with ML-ready rows.
        2. `JSONStreamAdapter`:
           Ingests single JSON objects, JSON arrays, or NDJSON (JSON Lines)
           from strings, raw bytes, dicts, or lists — enforcing byte/row caps,
           strict RFC-8259 JSON parsing, Pydantic v2 validation, and the
           Pre-ML Sensor Health Gate.
        3. `HardwareSerialAdapter` (Strictly Monitoring-Only):
           Read-only plug-in hook for future Arduino/ESP32/PLC serial telemetry
           (one JSON frame per line). Has NO write/control methods, quarantines
           corrupt frames without crashing the stream loop, and supports an
           injectable `line_reader` for hardware-free unit testing.
        4. `create_adapter(source_type, cfg)`:
           Config-driven factory reading `ingestion.data_source` from `config.yaml`.

LAYER DISCIPLINE (Zero Duplication):
    - Structural schema & CSV security live ONLY in `src/data/validator.py`.
    - Physical bounds, IDLE detection & stuck/clip checks live ONLY in
      `src/data/sensor_health.py`.
    - This module only adapts transport formats and wires those two gates.

INPUTS:
    - CSV file path or upload bytes (`CSVBatchAdapter`)
    - JSON dict / list / str / bytes / NDJSON (`JSONStreamAdapter`)
    - Serial port or mock line iterator (`HardwareSerialAdapter`)

OUTPUTS:
    - `IngestionBatchResult` (dataframe + health_report + `.ml_eligible_df`)
    - `StreamFrameResult` (one live hardware frame + health verdict + status)

HOW TO TEST (from project root with .venv activated):
    pytest tests/test_adapters.py -v
===============================================================================
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple, Union

import pandas as pd

from src.config import load_config
from src.data.sensor_health import (
    BatchHealthReport,
    HealthGateStatus,
    RowHealthResult,
    SensorHealthConfig,
    ThreadSafeStreamHealthGate,
    evaluate_batch_health,
)
from src.data.validator import (
    PayloadTooLargeError,
    SchemaValidationError,
    ValidatorConfig,
    validate_and_load_csv,
    validate_single_snapshot,
)

# Library-level logger only (no logging.basicConfig inside src/)
logger = logging.getLogger(__name__)

# Standard serial baud rates allowed for HardwareSerialAdapter sanity validation
ALLOWED_BAUDRATES = frozenset({9600, 19200, 38400, 57600, 115200, 230400, 460800, 500000, 921600})


# -----------------------------------------------------------------------------
# 1. EXPLICIT ADAPTER EXCEPTIONS & RESULT CONTRACTS
# -----------------------------------------------------------------------------

class AdapterError(ValueError):
    """Base exception for ingestion adapter errors."""


class AdapterConfigurationError(AdapterError):
    """Raised when an unknown adapter type or invalid adapter setting is passed."""


class HardwareAdapterError(AdapterError):
    """Raised when a hardware serial source is unavailable or misconfigured."""


@dataclass(frozen=True)
class IngestionMetadata:
    """Audit summary attached to every ingested batch."""

    source_type: str
    source_name: str
    total_rows: int
    ok_rows: int
    idle_rows: int
    sensor_fault_rows: int
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IngestionBatchResult:
    """
    Unified output emitted by all batch adapters (CSV, JSON, future Parquet/MQTT).

    Downstream pipelines read `.ml_eligible_df` for safe ML scoring while
    keeping full `dataframe` + `health_report` for audit logs and UI tables.
    """

    dataframe: pd.DataFrame
    health_report: BatchHealthReport
    metadata: IngestionMetadata

    @property
    def ml_eligible_df(self) -> pd.DataFrame:
        """Return a defensive copy containing ONLY rows that passed with status == OK."""
        ok_mask = self.health_report.row_statuses == HealthGateStatus.OK.value
        return self.dataframe.loc[ok_mask].copy()


@dataclass(frozen=True)
class StreamFrameResult:
    """Result for a single live hardware/stream telemetry frame."""

    machine_id: str
    canonical_row: Optional[Dict[str, Any]]
    health_result: Optional[RowHealthResult]
    parse_error: Optional[str] = None

    @property
    def is_ml_eligible(self) -> bool:
        """True only when frame parsed cleanly AND passed the live health gate as OK."""
        return (
            self.parse_error is None
            and self.canonical_row is not None
            and self.health_result is not None
            and self.health_result.is_ml_eligible
        )


# -----------------------------------------------------------------------------
# 2. ABSTRACT BASE ADAPTER CONTRACT
# -----------------------------------------------------------------------------

class BaseIngestionAdapter(ABC):
    """Abstract contract implemented by every software & hardware ingestion adapter."""

    def __init__(
        self,
        val_cfg: Optional[ValidatorConfig] = None,
        health_cfg: Optional[SensorHealthConfig] = None,
    ) -> None:
        app_cfg = load_config() if (val_cfg is None or health_cfg is None) else None
        self.val_cfg = (
            val_cfg if val_cfg is not None else ValidatorConfig.from_app_config(app_cfg)
        )
        self.health_cfg = (
            health_cfg
            if health_cfg is not None
            else SensorHealthConfig.from_app_config(app_cfg)
        )

    @property
    @abstractmethod
    def source_type(self) -> str:
        """Short canonical source identifier (e.g., 'csv', 'json', 'serial')."""

    @abstractmethod
    def load_batch(
        self,
        source: Any,
        *,
        mode: str = "inference",
        enable_stream_checks: bool = True,
        source_name: Optional[str] = None,
    ) -> IngestionBatchResult:
        """Ingest, validate, and health-gate a batch of telemetry records."""


# -----------------------------------------------------------------------------
# 3. CSV BATCH ADAPTER (Default Option B+ Software Source)
# -----------------------------------------------------------------------------

class CSVBatchAdapter(BaseIngestionAdapter):
    """Loads local CSV files or uploaded API bytes through validator + health gate."""

    @property
    def source_type(self) -> str:
        return "csv"

    def load_batch(
        self,
        source: Union[Path, str, bytes],
        *,
        mode: str = "inference",
        enable_stream_checks: bool = True,
        source_name: Optional[str] = None,
    ) -> IngestionBatchResult:
        inferred_name = source_name or (
            Path(source).name if isinstance(source, (str, Path)) else "uploaded_bytes.csv"
        )
        df = validate_and_load_csv(
            source=source,
            val_cfg=self.val_cfg,
            mode=mode,
            enforce_row_limit=True,
        )
        health_report = evaluate_batch_health(
            df=df,
            gate_cfg=self.health_cfg,
            enable_stream_checks=enable_stream_checks,
            enforce_row_limit=True,
        )

        summary = health_report.summary
        metadata = IngestionMetadata(
            source_type=self.source_type,
            source_name=inferred_name,
            total_rows=summary["total_rows"],
            ok_rows=summary["ok_rows"],
            idle_rows=summary["idle_rows"],
            sensor_fault_rows=summary["sensor_fault_rows"],
            extra={"mode": mode, "stream_flags": list(health_report.stream_flag_names)},
        )
        logger.debug(
            "CSVBatchAdapter ingested %s (%d rows: ok=%d, idle=%d, fault=%d)",
            inferred_name,
            summary["total_rows"],
            summary["ok_rows"],
            summary["idle_rows"],
            summary["sensor_fault_rows"],
        )
        return IngestionBatchResult(
            dataframe=df,
            health_report=health_report,
            metadata=metadata,
        )


# -----------------------------------------------------------------------------
# 4. JSON / NDJSON STREAM ADAPTER (API & Replay Source)
# -----------------------------------------------------------------------------

def _reject_nonstandard_json_constant(token: str) -> None:
    """Block non-RFC-8259 JSON tokens (`NaN`, `Infinity`, `-Infinity`) cleanly."""
    raise SchemaValidationError(
        f"Non-standard JSON numeric constant rejected: {token!r}. Use finite JSON numbers."
    )


def _decode_json_records(
    source: Union[Mapping[str, Any], List[Mapping[str, Any]], str, bytes, Path],
    max_bytes: int,
    max_rows: int,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Parse single dict, list of dicts, JSON string/bytes, NDJSON, or JSON file path
    into a list of raw dicts while strictly enforcing byte and row caps.
    """
    if isinstance(source, Mapping):
        return [dict(source)], "inline_json_object"

    if isinstance(source, list):
        if len(source) == 0:
            raise SchemaValidationError("JSON record list is empty (0 records).")
        if len(source) > max_rows:
            raise PayloadTooLargeError(
                f"JSON record count ({len(source):,}) exceeds limit ({max_rows:,})."
            )
        if not all(isinstance(item, Mapping) for item in source):
            raise SchemaValidationError("All items in JSON list must be dict objects.")
        return [dict(item) for item in source], "inline_json_list"

    source_name = "inline_json_payload"
    if isinstance(source, Path):
        if not source.is_file():
            raise SchemaValidationError(f"JSON file not found: {source}")
        size = source.stat().st_size
        if size == 0:
            raise SchemaValidationError(f"JSON file is empty (0 bytes): {source}")
        if size > max_bytes:
            raise PayloadTooLargeError(
                f"JSON file size ({size / (1024 * 1024):.2f} MB) exceeds limit."
            )
        raw_bytes = source.read_bytes()
        source_name = source.name
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
        if len(raw_bytes) == 0:
            raise SchemaValidationError("JSON bytes payload is empty (0 bytes).")
        if len(raw_bytes) > max_bytes:
            raise PayloadTooLargeError(
                f"JSON payload size ({len(raw_bytes) / (1024 * 1024):.2f} MB) exceeds limit."
            )
    elif isinstance(source, str):
        raw_bytes = source.encode("utf-8")
        if len(raw_bytes) == 0:
            raise SchemaValidationError("JSON string payload is empty.")
        if len(raw_bytes) > max_bytes:
            raise PayloadTooLargeError(
                f"JSON string size ({len(raw_bytes) / (1024 * 1024):.2f} MB) exceeds limit."
            )
    else:
        raise SchemaValidationError(
            f"Unsupported JSON source type: {type(source).__name__}."
        )

    if b"\x00" in raw_bytes[:4096]:
        raise SchemaValidationError("Binary content detected (null bytes) in JSON payload.")

    try:
        text = raw_bytes.decode("utf-8-sig").strip()
    except UnicodeDecodeError as exc:
        raise SchemaValidationError(f"Invalid UTF-8 JSON encoding: {exc}") from exc

    if not text:
        raise SchemaValidationError("JSON payload contains whitespace only.")

    # Fast path: standard JSON object `{...}` or JSON array `[{...}, ...]`
    try:
        parsed = json.loads(text, parse_constant=_reject_nonstandard_json_constant)
        if isinstance(parsed, dict):
            return [parsed], source_name
        if isinstance(parsed, list):
            if len(parsed) == 0:
                raise SchemaValidationError("JSON array payload is empty ([]).")
            if len(parsed) > max_rows:
                raise PayloadTooLargeError(
                    f"JSON array length ({len(parsed):,}) exceeds limit ({max_rows:,})."
                )
            if not all(isinstance(item, dict) for item in parsed):
                raise SchemaValidationError("JSON array must contain only JSON objects.")
            return parsed, source_name
        raise SchemaValidationError("JSON root must be an object or an array of objects.")
    except json.JSONDecodeError:
        # Fallback path: NDJSON / JSON Lines (one JSON object per non-empty line)
        records: List[Dict[str, Any]] = []
        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            clean_line = raw_line.strip()
            if not clean_line:
                continue
            if len(records) >= max_rows:
                raise PayloadTooLargeError(
                    f"NDJSON stream exceeds maximum allowed batch size ({max_rows:,} rows)."
                )
            try:
                obj = json.loads(
                    clean_line, parse_constant=_reject_nonstandard_json_constant
                )
            except json.JSONDecodeError as exc:
                raise SchemaValidationError(
                    f"Malformed JSON/NDJSON at line {line_no}: {exc}"
                ) from exc
            if not isinstance(obj, dict):
                raise SchemaValidationError(
                    f"NDJSON line {line_no} must be a JSON object, got {type(obj).__name__}."
                )
            records.append(obj)

        if not records:
            raise SchemaValidationError("No JSON records found in payload.")
        return records, source_name


class JSONStreamAdapter(BaseIngestionAdapter):
    """Ingests single JSON snapshots, JSON arrays, or NDJSON logs cleanly."""

    @property
    def source_type(self) -> str:
        return "json"

    def load_batch(
        self,
        source: Union[Mapping[str, Any], List[Mapping[str, Any]], str, bytes, Path],
        *,
        mode: str = "inference",
        enable_stream_checks: bool = True,
        source_name: Optional[str] = None,
    ) -> IngestionBatchResult:
        if mode != "inference":
            raise AdapterConfigurationError(
                "JSONStreamAdapter supports mode='inference' only; use CSVBatchAdapter for training."
            )

        raw_records, inferred_name = _decode_json_records(
            source=source,
            max_bytes=self.val_cfg.max_upload_bytes,
            max_rows=self.val_cfg.max_batch_rows,
        )

        # Validate every record against Pydantic v2 AI4ISnapshotInput
        canonical_rows: List[Dict[str, Any]] = []
        for idx, rec in enumerate(raw_records):
            try:
                validated = validate_single_snapshot(rec)
            except SchemaValidationError as exc:
                raise SchemaValidationError(
                    f"JSON record index {idx} failed schema validation: {exc}"
                ) from exc
            canonical_rows.append(validated.to_canonical_dict())

        df = pd.DataFrame(canonical_rows)
        health_report = evaluate_batch_health(
            df=df,
            gate_cfg=self.health_cfg,
            enable_stream_checks=enable_stream_checks,
            enforce_row_limit=True,
        )

        summary = health_report.summary
        final_name = source_name or inferred_name
        metadata = IngestionMetadata(
            source_type=self.source_type,
            source_name=final_name,
            total_rows=summary["total_rows"],
            ok_rows=summary["ok_rows"],
            idle_rows=summary["idle_rows"],
            sensor_fault_rows=summary["sensor_fault_rows"],
            extra={"mode": mode, "stream_flags": list(health_report.stream_flag_names)},
        )
        return IngestionBatchResult(
            dataframe=df,
            health_report=health_report,
            metadata=metadata,
        )


# -----------------------------------------------------------------------------
# 5. FUTURE HARDWARE SERIAL ADAPTER (Strictly Monitoring-Only Read Hook)
# -----------------------------------------------------------------------------

class HardwareSerialAdapter(BaseIngestionAdapter):
    """
    Monitoring-only plug-and-play adapter for future USB/Serial microcontroller
    telemetry (e.g., Arduino / ESP32 emitting one JSON line per reading).

    Safety & Isolation Guarantees:
        - Strictly READ-ONLY: Exposes ZERO write/command/motor-stop methods
          (enforces SRS monitoring-only DSS boundary).
        - Quarantine on bad frames: A corrupted serial line (EMI noise, partial
          packet) returns `StreamFrameResult(parse_error=...)` instead of
          crashing the entire live monitoring loop.
        - Hardware-free testing: Pass `line_reader` (a callable returning an
          iterator of JSON lines) to test live streaming without a physical COM port.
    """

    def __init__(
        self,
        port: str = "COM3",
        baudrate: int = 115200,
        machine_id: str = "SERIAL-NODE-01",
        timeout_sec: float = 2.0,
        max_line_bytes: int = 4096,
        line_reader: Optional[Callable[[], Iterator[Union[str, bytes]]]] = None,
        val_cfg: Optional[ValidatorConfig] = None,
        health_cfg: Optional[SensorHealthConfig] = None,
        max_events_per_sec: Optional[int] = 20,
    ) -> None:
        super().__init__(val_cfg=val_cfg, health_cfg=health_cfg)

        clean_port = str(port).strip()
        if not clean_port or len(clean_port) > 64:
            raise AdapterConfigurationError("Serial port name must be 1..64 characters.")
        if baudrate not in ALLOWED_BAUDRATES:
            raise AdapterConfigurationError(
                f"Unsupported baudrate {baudrate}; expected one of {sorted(ALLOWED_BAUDRATES)}."
            )
        if timeout_sec <= 0:
            raise AdapterConfigurationError("timeout_sec must be > 0.")
        if max_line_bytes < 64:
            raise AdapterConfigurationError("max_line_bytes must be >= 64.")

        self.port = clean_port
        self.baudrate = baudrate
        self.machine_id = machine_id.strip() or "SERIAL-NODE-01"
        self.timeout_sec = timeout_sec
        self.max_line_bytes = max_line_bytes
        self._line_reader = line_reader
        self._stream_gate = ThreadSafeStreamHealthGate(
            gate_cfg=self.health_cfg,
            max_events_per_sec=max_events_per_sec,
        )

    @property
    def source_type(self) -> str:
        return "serial"

    def _open_serial_lines(self, max_frames: int) -> Iterator[Union[str, bytes]]:
        """Yield raw lines from an injected mock reader or real `pyserial` port."""
        if self._line_reader is not None:
            for idx, line in enumerate(self._line_reader()):
                if idx >= max_frames:
                    break
                yield line
            return

        # Real hardware path: lazy import so Option B+ software runs need zero pyserial
        try:
            import serial  # type: ignore[import-not-found]
        except ImportError as exc:
            raise HardwareAdapterError(
                "HardwareSerialAdapter requires `pyserial` for live COM ports. "
                "Install it (`pip install pyserial`) when connecting physical hardware, "
                "or pass an injectable `line_reader` for software simulation."
            ) from exc

        try:
            with serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=self.timeout_sec,
            ) as conn:
                for _ in range(max_frames):
                    raw_line = conn.readline(self.max_line_bytes + 1)
                    if not raw_line:
                        continue
                    yield raw_line
        except Exception as exc:
            raise HardwareAdapterError(
                f"Failed to read from serial port {self.port!r} @ {self.baudrate} baud: {exc}"
            ) from exc

    def stream_frames(self, max_frames: int = 100) -> Iterator[StreamFrameResult]:
        """
        Yield live validated & health-gated `StreamFrameResult` objects.

        Malformed serial lines are safely quarantined in `StreamFrameResult.parse_error`
        so electrical noise on one packet never kills the monitoring loop.
        """
        if max_frames < 1:
            raise ValueError("max_frames must be >= 1.")

        for raw_line in self._open_serial_lines(max_frames=max_frames):
            try:
                if isinstance(raw_line, (bytes, bytearray)):
                    if len(raw_line) > self.max_line_bytes:
                        raise SchemaValidationError("Serial frame exceeded max_line_bytes.")
                    if b"\x00" in raw_line:
                        raise SchemaValidationError("Null byte detected in serial frame.")
                    text = raw_line.decode("utf-8").strip()
                else:
                    text = str(raw_line).strip()
                    if len(text.encode("utf-8")) > self.max_line_bytes:
                        raise SchemaValidationError("Serial frame exceeded max_line_bytes.")

                if not text:
                    continue

                parsed = json.loads(text, parse_constant=_reject_nonstandard_json_constant)
                if not isinstance(parsed, dict):
                    raise SchemaValidationError("Serial JSON frame must be an object.")

                validated = validate_single_snapshot(parsed)
                canonical = validated.to_canonical_dict()
                frame_machine_id = canonical.get("Product ID") or self.machine_id
                health_res = self._stream_gate.ingest(frame_machine_id, canonical)
                yield StreamFrameResult(
                    machine_id=frame_machine_id,
                    canonical_row=canonical,
                    health_result=health_res,
                )
            except Exception as exc:
                logger.warning("Quarantined malformed serial frame: %s", exc)
                yield StreamFrameResult(
                    machine_id=self.machine_id,
                    canonical_row=None,
                    health_result=None,
                    parse_error=str(exc),
                )

    def load_batch(
        self,
        source: Optional[int] = None,
        *,
        mode: str = "inference",
        enable_stream_checks: bool = True,
        source_name: Optional[str] = None,
    ) -> IngestionBatchResult:
        """
        Collect up to `source` frames (default 50, capped by `max_batch_rows`)
        from the serial stream into a standard `IngestionBatchResult`.
        """
        if mode != "inference":
            raise AdapterConfigurationError("HardwareSerialAdapter supports mode='inference' only.")

        max_frames = 50 if source is None else int(source)
        if max_frames < 1:
            raise AdapterConfigurationError("Frame count for HardwareSerialAdapter must be >= 1.")
        if max_frames > self.val_cfg.max_batch_rows:
            raise PayloadTooLargeError(
                f"Requested serial frames ({max_frames:,}) exceed max_batch_rows "
                f"({self.val_cfg.max_batch_rows:,})."
            )

        valid_rows: List[Dict[str, Any]] = []
        quarantined_count = 0
        for frame in self.stream_frames(max_frames=max_frames):
            if frame.parse_error is not None or frame.canonical_row is None:
                quarantined_count += 1
                continue
            valid_rows.append(frame.canonical_row)

        if not valid_rows:
            raise HardwareAdapterError(
                f"No valid telemetry frames received from {self.port!r} "
                f"(quarantined={quarantined_count})."
            )

        df = pd.DataFrame(valid_rows)
        health_report = evaluate_batch_health(
            df=df,
            gate_cfg=self.health_cfg,
            enable_stream_checks=enable_stream_checks,
            enforce_row_limit=True,
        )
        summary = health_report.summary
        metadata = IngestionMetadata(
            source_type=self.source_type,
            source_name=source_name or f"serial:{self.port}@{self.baudrate}",
            total_rows=summary["total_rows"],
            ok_rows=summary["ok_rows"],
            idle_rows=summary["idle_rows"],
            sensor_fault_rows=summary["sensor_fault_rows"],
            extra={
                "quarantined_malformed_frames": quarantined_count,
                "monitoring_only": True,
            },
        )
        return IngestionBatchResult(
            dataframe=df,
            health_report=health_report,
            metadata=metadata,
        )


# -----------------------------------------------------------------------------
# 6. CONFIG-DRIVEN PLUG-AND-PLAY FACTORY
# -----------------------------------------------------------------------------

def create_adapter(
    source_type: Optional[str] = None,
    cfg: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> BaseIngestionAdapter:
    """
    Instantiate the configured ingestion adapter (`csv` | `json` | `serial`).

    Reads `ingestion.data_source` from `config.yaml` when `source_type` is None.
    """
    app_cfg = cfg if cfg is not None else load_config()
    selected = (
        source_type
        if source_type is not None
        else str(app_cfg.get("ingestion", {}).get("data_source", "csv"))
    )
    key = selected.strip().lower()

    val_cfg = ValidatorConfig.from_app_config(app_cfg)
    health_cfg = SensorHealthConfig.from_app_config(app_cfg)

    if key == "csv":
        return CSVBatchAdapter(val_cfg=val_cfg, health_cfg=health_cfg)
    if key == "json":
        return JSONStreamAdapter(val_cfg=val_cfg, health_cfg=health_cfg)
    if key == "serial":
        return HardwareSerialAdapter(val_cfg=val_cfg, health_cfg=health_cfg, **kwargs)

    raise AdapterConfigurationError(
        f"Unsupported ingestion adapter {source_type!r}. Expected 'csv', 'json', or 'serial'."
    )