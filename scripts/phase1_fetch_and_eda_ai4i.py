"""
===============================================================================
FILE: scripts/phase1_fetch_and_eda_ai4i.py
PHASE: Phase 1 — Step 4 (Hardened Data Acquisition, Integrity Audit & EDA)
===============================================================================

PURPOSE (What this file does):
    1. Safely acquires the official UCI AI4I 2020 Predictive Maintenance dataset
       (UCI ID=601, CC BY 4.0) with retry handling and caches it locally at
       `data/raw/ai4i/ai4i2020.csv` using crash-safe atomic file writes.
    2. Normalizes header drift (UTF-8 BOM, stray spaces, `UID` vs `UDI`, and
       missing physical units from `ucimlrepo`) and blocks duplicate columns.
    3. Audits file integrity (size bounds, SHA-256 hash) and data quality
       (missing values, non-numeric strings, NaN/Inf, invalid categories,
       physical bounds from `config.yaml`, class imbalance, and label conflicts).
    4. Exports a strict-JSON (`allow_nan=False`) audit report and a 2-panel
       EDA chart with guaranteed matplotlib memory cleanup.

SECURITY & RELIABILITY CONTROLS ENFORCED:
    - Path traversal protection via `resolve_project_path()` (SRS SEC-04)
    - Max file-size cap before loading into pandas to prevent OOM (SRS SEC-02)
    - Windows-safe atomic writes (`mkstemp` -> close -> `os.replace`)
    - Strict finite numeric checks & physical bounds validation (SRS FR-01/FR-02)

INPUTS:
    - `config.yaml` loaded via `src/config.py`
    - Official UCI Repository ID 601 (fetched only if local CSV is missing/empty)

OUTPUTS:
    - `data/raw/ai4i/ai4i2020.csv`           : Canonical raw dataset (git-ignored)
    - `reports/phase1_ai4i_eda_summary.json` : Structured EDA & SHA-256 audit log
    - `reports/figures/phase1_ai4i_eda.png`  : Failure mode & power distribution chart

HOW TO RUN (from project root with .venv activated):
    python -m scripts.phase1_fetch_and_eda_ai4i
===============================================================================
"""

import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Headless backend: saves PNGs directly to disk without opening GUI popups.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config, resolve_project_path

# Structured terminal logging with timestamps and severity levels
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase1_eda")

# Strict 14-column contract for UCI AI4I 2020
EXPECTED_COLUMNS: List[str] = [
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",  # Tool Wear Failure
    "HDF",  # Heat Dissipation Failure
    "PWF",  # Power Failure
    "OSF",  # Overstrain Failure
    "RNF",  # Random Failure (excluded from multi-label ML targets later)
]

MODE_COLS: List[str] = ["TWF", "HDF", "PWF", "OSF", "RNF"]
BINARY_COLS: List[str] = ["Machine failure"] + MODE_COLS
NUMERIC_SENSOR_COLS: List[str] = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
ALLOWED_MACHINE_TYPES = {"L", "M", "H"}

# Mapping between config.yaml bound keys and canonical AI4I sensor column names
BOUNDS_COLUMN_MAP: Dict[str, str] = {
    "air_temp_k": "Air temperature [K]",
    "process_temp_k": "Process temperature [K]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
}

# Lowercase alias map to normalize differences between ucimlrepo & manual CSVs
COLUMN_ALIASES: Dict[str, str] = {
    "udi": "UDI",
    "uid": "UDI",  # ucimlrepo returns 'UID'; canonical UCI CSV uses 'UDI'
    "product id": "Product ID",
    "product_id": "Product ID",
    "type": "Type",
    "air temperature": "Air temperature [K]",
    "air temperature [k]": "Air temperature [K]",
    "process temperature": "Process temperature [K]",
    "process temperature [k]": "Process temperature [K]",
    "rotational speed": "Rotational speed [rpm]",
    "rotational speed [rpm]": "Rotational speed [rpm]",
    "torque": "Torque [Nm]",
    "torque [nm]": "Torque [Nm]",
    "tool wear": "Tool wear [min]",
    "tool wear [min]": "Tool wear [min]",
    "machine failure": "Machine failure",
    "twf": "TWF",
    "hdf": "HDF",
    "pwf": "PWF",
    "osf": "OSF",
    "rnf": "RNF",
}


# -----------------------------------------------------------------------------
# 1. CRASH-SAFE ATOMIC FILE HELPERS (Windows-Safe)
# -----------------------------------------------------------------------------

def atomic_write_text(target: Path, content: str) -> None:
    """
    Write UTF-8 text atomically using a same-directory temp file + os.replace().

    Why same directory + closing before replace:
        1. Same directory guarantees the temp file and target live on the same
           disk volume, making `os.replace()` an atomic rename.
        2. On Windows (NTFS), leaving the file open causes WinError 32 during
           rename, so the handle is strictly closed before `os.replace()`.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        # Clean up partial temp file if anything fails (including Ctrl+C)
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_csv(df: pd.DataFrame, target: Path) -> None:
    """Save a DataFrame to CSV atomically (Windows-safe handle cleanup)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    os.close(fd)  # Release Windows file lock before pandas opens tmp_path
    tmp_path = Path(tmp_name)
    try:
        df.to_csv(tmp_path, index=False, encoding="utf-8")
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_save_figure(fig: plt.Figure, target: Path) -> None:
    """Save a Matplotlib figure atomically as PNG (explicit format prevents .tmp error)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    os.close(fd)  # Release Windows file lock before matplotlib writes
    tmp_path = Path(tmp_name)
    try:
        fig.savefig(tmp_path, format="png", dpi=150)
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


# -----------------------------------------------------------------------------
# 2. INTEGRITY, NORMALIZATION & DATA ACQUISITION
# -----------------------------------------------------------------------------

def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 digest in fixed 64 KB chunks (constant low RAM usage)."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize CSV column headers into our canonical SRS v1.1 schema.

    Edge cases handled:
        - Strips UTF-8 BOM (`\\ufeff`) and leading/trailing spaces.
        - Maps case-insensitive aliases (`UID` -> `UDI`, missing unit tags).
        - Detects and rejects duplicate columns created after normalization
          (e.g., if a malformed file contained both `UID` and `UDI`).
    """
    new_columns: List[str] = []
    for raw_col in df.columns:
        cleaned = str(raw_col).replace("\ufeff", "").strip()
        canonical = COLUMN_ALIASES.get(cleaned.lower(), cleaned)
        new_columns.append(canonical)

    df_out = df.copy()
    df_out.columns = new_columns

    # Catch duplicate column names immediately so downstream slicing never breaks
    duplicates = df_out.columns[df_out.columns.duplicated()].tolist()
    if duplicates:
        raise ValueError(
            f"Duplicate columns detected after header normalization: {duplicates}"
        )
    return df_out


def validate_file_safety(csv_path: Path, max_bytes: int) -> None:
    """Ensure target path is a regular, non-empty file within the size cap."""
    if not csv_path.is_file():
        raise ValueError(f"Expected a regular CSV file, but found: {csv_path}")
    size_bytes = csv_path.stat().st_size
    if size_bytes == 0:
        raise ValueError(f"CSV file is empty (0 bytes): {csv_path}")
    if size_bytes > max_bytes:
        raise ValueError(
            f"CSV file size ({size_bytes / (1024 * 1024):.2f} MB) exceeds "
            f"configured safety limit ({max_bytes / (1024 * 1024):.2f} MB)."
        )


def ensure_ai4i_csv(
    csv_path: Path,
    max_bytes: int,
    max_retries: int = 2,
    retry_delay_sec: float = 2.0,
) -> Path:
    """
    Ensure `ai4i2020.csv` exists locally and is valid; fetch from UCI if missing.

    Edge cases handled:
        - Auto-recovers if an interrupted previous download left a 0-byte file.
        - Retries transient network errors cleanly before failing with manual URL.
    """
    if csv_path.exists():
        if not csv_path.is_file():
            raise ValueError(f"Path exists but is not a file: {csv_path}")
        if csv_path.stat().st_size > 0:
            validate_file_safety(csv_path, max_bytes)
            logger.info("Using cached local dataset: %s", csv_path)
            return csv_path
        logger.warning("Found 0-byte cached file at %s; re-downloading fresh copy.", csv_path)

    logger.info("Downloading official UCI AI4I 2020 dataset (ID=601)...")
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise RuntimeError(
            "Package 'ucimlrepo' is missing. Run `pip install -r requirements.txt` "
            "inside .venv, or download ai4i2020.csv manually from "
            "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset "
            f"and save it to: {csv_path}"
        ) from exc

    last_error: Optional[Exception] = None
    for attempt in range(1, max_retries + 2):
        try:
            dataset = fetch_ucirepo(id=601)
            df = getattr(dataset.data, "original", None)
            if df is None or df.empty:
                raise ValueError("UCI API returned an empty DataFrame.")
            df = standardize_columns(df)
            atomic_write_csv(df, csv_path)
            validate_file_safety(csv_path, max_bytes)
            logger.info("Saved canonical UCI AI4I 2020 dataset -> %s", csv_path)
            return csv_path
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Download attempt %d/%d failed: %s", attempt, max_retries + 1, exc
            )
            if attempt <= max_retries:
                time.sleep(retry_delay_sec)

    raise RuntimeError(
        f"Failed to fetch UCI AI4I 2020 after {max_retries + 1} attempts. "
        "Check internet connection or manually download ai4i2020.csv from "
        "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset "
        f"into {csv_path}. Last error: {last_error}"
    ) from last_error


# -----------------------------------------------------------------------------
# 3. DATA QUALITY & PHYSICS AUDIT
# -----------------------------------------------------------------------------

def safe_min_max(series: pd.Series) -> List[Optional[float]]:
    """Return [min, max] over finite values only; returns [None, None] if empty."""
    finite = series[np.isfinite(series)]
    if finite.empty:
        return [None, None]
    return [round(float(finite.min()), 2), round(float(finite.max()), 2)]


def audit_dataframe_quality(
    df: pd.DataFrame,
    bounds_cfg: Dict[str, List[float]],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validate schema, data types, finite numbers, allowed categories, binary
    flags, and configured physical bounds.
    """
    # 1. Fail-fast schema gate showing both missing AND actual columns
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset schema mismatch! Missing: {missing_cols} | "
            f"Available: {list(df.columns)}"
        )

    if len(df) == 0:
        raise ValueError("Dataset contains 0 rows; cannot run EDA.")

    clean_df = df.copy()
    non_numeric_or_nan: Dict[str, int] = {}
    infinite_counts: Dict[str, int] = {}
    out_of_bounds_counts: Dict[str, int] = {}

    # 2. Coerce numeric sensor columns safely & detect corrupted strings / NaN / Inf
    for col in NUMERIC_SENSOR_COLS:
        coerced = pd.to_numeric(clean_df[col], errors="coerce")
        non_numeric_or_nan[col] = int(coerced.isna().sum())
        infinite_counts[col] = int(np.isinf(coerced.fillna(0.0)).sum())
        clean_df[col] = coerced

    # 3. Validate categorical 'Type' values (must be L, M, or H)
    clean_df["Type"] = clean_df["Type"].astype(str).str.strip()
    invalid_types = sorted(set(clean_df["Type"].unique()) - ALLOWED_MACHINE_TYPES)

    # 4. Validate binary flag columns (must strictly contain 0 or 1)
    invalid_binary_flags: Dict[str, int] = {}
    for col in BINARY_COLS:
        coerced_bin = pd.to_numeric(clean_df[col], errors="coerce")
        bad_mask = coerced_bin.isna() | (~coerced_bin.isin([0, 1]))
        invalid_binary_flags[col] = int(bad_mask.sum())
        clean_df[col] = coerced_bin.fillna(-1).astype(int)

    # 5. Audit physical bounds from config.yaml (verifies Sensor Health Gate settings)
    for cfg_key, col_name in BOUNDS_COLUMN_MAP.items():
        if cfg_key in bounds_cfg and len(bounds_cfg[cfg_key]) == 2:
            low, high = float(bounds_cfg[cfg_key][0]), float(bounds_cfg[cfg_key][1])
            vals = clean_df[col_name]
            oob_mask = np.isfinite(vals) & ((vals < low) | (vals > high))
            out_of_bounds_counts[col_name] = int(oob_mask.sum())

    # 6. Check identifier uniqueness (UDI and Product ID should be unique per row)
    duplicate_udi_count = int(clean_df["UDI"].duplicated().sum())
    duplicate_product_id_count = int(clean_df["Product ID"].duplicated().sum())

    quality_report = {
        "missing_or_non_numeric_per_sensor": non_numeric_or_nan,
        "infinite_values_per_sensor": infinite_counts,
        "invalid_machine_types": invalid_types,
        "invalid_binary_flag_rows": invalid_binary_flags,
        "out_of_config_physical_bounds": out_of_bounds_counts,
        "duplicate_udi_rows": duplicate_udi_count,
        "duplicate_product_id_rows": duplicate_product_id_count,
    }
    return clean_df, quality_report


def generate_eda_plot(
    df: pd.DataFrame,
    power_w: pd.Series,
    mode_counts: Dict[str, int],
    fig_path: Path,
) -> None:
    """Create and atomically save the 2-panel EDA figure with guaranteed cleanup."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=150)
    try:
        # Panel A: Failure mode counts (highlights low support on TWF & RNF)
        counts = [mode_counts[col] for col in MODE_COLS]
        bars = axes[0].bar(
            MODE_COLS,
            counts,
            color=["#0284c7", "#dc2626", "#d97706", "#7c3aed", "#64748b"],
        )
        axes[0].set_title(
            f"AI4I 2020 Failure Mode Counts (N = {len(df):,})", fontweight="bold"
        )
        axes[0].set_ylabel("Row Count")
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)
        max_bar = max(counts) if counts else 1
        axes[0].set_ylim(0, max_bar * 1.15 + 1)
        for bar, count in zip(bars, counts):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max_bar * 0.02,
                str(count),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

        # Panel B: Finite mechanical power overlap between Normal (0) & Failure (1)
        finite_mask = np.isfinite(power_w)
        normal_p = power_w[finite_mask & (df["Machine failure"] == 0)]
        fail_p = power_w[finite_mask & (df["Machine failure"] == 1)]

        if not normal_p.empty:
            axes[1].hist(normal_p, bins=40, alpha=0.65, label="Normal (0)", color="#16a34a")
        if not fail_p.empty:
            axes[1].hist(fail_p, bins=40, alpha=0.80, label="Failure (1)", color="#dc2626")

        axes[1].set_title("Derived Mechanical Power Distribution (Watts)", fontweight="bold")
        axes[1].set_xlabel("Power [W] = Torque * (2 * pi * RPM / 60)")
        axes[1].set_ylabel("Count")
        if not normal_p.empty or not fail_p.empty:
            axes[1].legend()
        axes[1].grid(axis="y", linestyle="--", alpha=0.4)

        plt.tight_layout()
        atomic_save_figure(fig, fig_path)
    finally:
        # Always close figure to avoid memory leaks even if saving fails
        plt.close(fig)


def run_eda(csv_path: Path, reports_dir: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run deterministic EDA audit and persist verified JSON summary + chart."""
    max_mb = float(cfg.get("ingestion", {}).get("max_upload_mb", 10))
    max_bytes = int(max_mb * 1024 * 1024)
    validate_file_safety(csv_path, max_bytes)

    # Read with utf-8-sig so any Excel UTF-8 BOM (\ufeff) is stripped cleanly
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Failed to parse CSV safely at {csv_path}: {exc}") from exc

    # Normalize cached CSV once on disk if headers drifted (e.g., UID -> UDI)
    original_cols = list(df.columns)
    df = standardize_columns(df)
    if list(df.columns) != original_cols:
        atomic_write_csv(df, csv_path)
        logger.info("Normalized headers (%s -> %s) and updated cached CSV atomically.",
                    original_cols[0] if original_cols else "?", df.columns[0])

    # Compute SHA-256 on the final canonical CSV bytes stored on disk
    sha256_hex = compute_sha256(csv_path)

    # Run deep quality & bounds audit
    bounds_cfg = cfg.get("sensor_health_gate", {}).get("bounds_ai4i", {})
    clean_df, quality_report = audit_dataframe_quality(df, bounds_cfg)

    total_rows = int(len(clean_df))
    n_failures = int((clean_df["Machine failure"] == 1).sum())
    failure_rate_pct = round((n_failures / total_rows) * 100.0, 3)

    # Audit label consistency (Machine failure vs. OR of the 5 mode flags)
    any_mode = clean_df[MODE_COLS].eq(1).any(axis=1)
    fail_no_mode = clean_df[(clean_df["Machine failure"] == 1) & (~any_mode)]
    mode_no_fail = clean_df[(clean_df["Machine failure"] == 0) & any_mode]
    rnf_only_no_fail = clean_df[(clean_df["Machine failure"] == 0) & (clean_df["RNF"] == 1)]
    multi_mode = clean_df[clean_df[["TWF", "HDF", "PWF", "OSF"]].eq(1).sum(axis=1) > 1]

    # Exact physics formulas (for EDA verification only — never hardcoded as ML rules)
    power_w = clean_df["Torque [Nm]"] * (
        2.0 * np.pi * clean_df["Rotational speed [rpm]"] / 60.0
    )
    temp_diff = clean_df["Process temperature [K]"] - clean_df["Air temperature [K]"]
    wear_torque = clean_df["Tool wear [min]"] * clean_df["Torque [Nm]"]

    mode_counts = {col: int((clean_df[col] == 1).sum()) for col in MODE_COLS}

    summary: Dict[str, Any] = {
        "dataset": "UCI AI4I 2020 Predictive Maintenance (ID=601, CC BY 4.0)",
        "file_sha256": sha256_hex,
        "file_size_bytes": int(csv_path.stat().st_size),
        "rows": total_rows,
        "columns": int(clean_df.shape[1]),
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "machine_failure_count": n_failures,
        "machine_failure_rate_pct": failure_rate_pct,
        "naive_always_normal_accuracy_pct": round(100.0 - failure_rate_pct, 3),
        "failure_mode_counts": mode_counts,
        "multi_label_rows_gt1_mode": int(len(multi_mode)),
        "inconsistent_rows": {
            "failure_1_but_no_mode_flag": int(len(fail_no_mode)),
            "failure_0_but_mode_flag_1": int(len(mode_no_fail)),
            "rnf_1_with_failure_0": int(len(rnf_only_no_fail)),
        },
        "type_distribution": {
            str(k): int(v) for k, v in clean_df["Type"].value_counts().items()
        },
        "physics_ranges": {
            "power_w_min_max": safe_min_max(power_w),
            "temp_diff_k_min_max": safe_min_max(temp_diff),
            "wear_torque_min_max": safe_min_max(wear_torque),
        },
        "quality_audit": quality_report,
    }

    # Persist JSON strictly (allow_nan=False rejects invalid JSON NaN/Infinity)
    summary_path = reports_dir / "phase1_ai4i_eda_summary.json"
    json_payload = json.dumps(summary, indent=2, allow_nan=False)
    atomic_write_text(summary_path, json_payload)

    # Generate & atomically save 2-panel EDA visualization
    fig_path = reports_dir / "figures" / "phase1_ai4i_eda.png"
    generate_eda_plot(clean_df, power_w, mode_counts, fig_path)

    print("\n=== PHASE 1 HARDENED EDA AUDIT SUMMARY ===")
    print(json_payload)
    logger.info("Saved verified JSON summary -> %s", summary_path)
    logger.info("Saved verified EDA figure   -> %s", fig_path)
    return summary


def main() -> None:
    """Entry point: load config, resolve safe paths, acquire dataset, and run EDA."""
    cfg = load_config()
    try:
        raw_rel_path = cfg["modules"]["ai4i"]["raw_csv_path"]
        max_mb = float(cfg["ingestion"]["max_upload_mb"])
    except KeyError as exc:
        raise KeyError(f"Missing required key in config.yaml: {exc}") from exc

    ai4i_csv_path = resolve_project_path(raw_rel_path)
    reports_root = resolve_project_path("reports")
    max_bytes = int(max_mb * 1024 * 1024)

    ensure_ai4i_csv(ai4i_csv_path, max_bytes=max_bytes)
    run_eda(ai4i_csv_path, reports_root, cfg)


if __name__ == "__main__":
    main()