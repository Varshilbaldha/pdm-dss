"""
===============================================================================
FILE: tests/test_ai4i_features.py
PHASE: Phase 2 — Step 3 Verification & Anti-Leakage Suite (SRS FR-03, RSK-01)
===============================================================================

PURPOSE (What this file verifies):
    Automated pytest tests proving mathematical correctness, zero data leakage,
    scikit-learn/XGBoost/SHAP compatibility, and fail-closed edge-case safety
    for `src/pipelines/ai4i/features.py`:
        1. Exact mechanical physics math (`temp_diff_k`, `power_w`, `wear_torque_min_nm`)
        2. Zero ID / target / extra-column leakage (`UDI`, `Product ID`,
           `Machine failure`, `TWF`–`RNF` strictly excluded)
        3. Zero train-test scaling leakage (`StandardScaler` statistics match
           `X_train` ONLY, untouched by extreme outliers in `X_test`)
        4. Fixed one-hot schema stability (single-row batch with only `"L"`
           still emits all 3 columns: `machine_type_L`, `_M`, `_H`)
        5. XGBoost & SHAP feature-name safety (zero `[`, `]`, `<` characters)
        6. Full `sklearn.base.clone()`, `joblib` round-trip, and CV fold index safety
        7. Fail-closed edge cases: empty df, missing col, duplicate headers,
           `NaN`, `Inf`, `bool`, `np.bool_`, float overflow, invalid `Type`,
           and caller DataFrame immutability
        8. Real 10,000-row UCI AI4I 2020 integration & speed check

HOW TO RUN (from project root with .venv activated):
    pytest tests/test_ai4i_features.py -v
===============================================================================
"""

import math
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.config import load_config, resolve_project_path
from src.pipelines.ai4i.features import (
    AI4IPhysicsFeatureTransformer,
    FINAL_MODEL_FEATURE_COLS,
    FORBIDDEN_LEAKAGE_COLS,
    FeatureEngineeringError,
    build_ai4i_preprocessor,
    split_ai4i_features_and_targets,
)


def _sample_df(with_leakage_cols: bool = True) -> pd.DataFrame:
    """Create a small, non-contiguous indexed sample AI4I DataFrame."""
    data = {
        "Type": ["m", " L ", "H", "L", "M", "H"],
        "Air temperature [K]": [298.0, 299.0, 300.0, 297.5, 298.5, 301.0],
        "Process temperature [K]": [308.0, 309.5, 311.0, 307.0, 308.0, 310.0],
        "Rotational speed [rpm]": [1500.0, 1400.0, 1600.0, 1550.0, 1450.0, 1300.0],
        "Torque [Nm]": [40.0, 45.0, 35.0, 42.0, 50.0, 55.0],
        "Tool wear [min]": [10.0, 20.0, 30.0, 0.0, 150.0, 210.0],
    }
    if with_leakage_cols:
        data.update(
            {
                "UDI": [101, 102, 103, 104, 105, 106],
                "Product ID": ["M1", "L2", "H3", "L4", "M5", "H6"],
                "Machine failure": [0, 1, 0, 0, 1, 1],
                "TWF": [0, 1, 0, 0, 0, 0],
                "HDF": [0, 0, 0, 0, 1, 0],
                "PWF": [0, 0, 0, 0, 0, 1],
                "OSF": [0, 0, 0, 0, 0, 1],
                "RNF": [0, 0, 1, 0, 0, 0],
                "Unexpected_Bonus_Col": [999, 888, 777, 666, 555, 444],
            }
        )
    return pd.DataFrame(data, index=[10, 25, 40, 55, 70, 99])


# -----------------------------------------------------------------------------
# 1. PHYSICS EXACTNESS & SCHEMA STABILITY
# -----------------------------------------------------------------------------

def test_physics_math_and_xgboost_safe_column_names() -> None:
    df = _sample_df(with_leakage_cols=True)
    preprocessor = build_ai4i_preprocessor(scale_numeric=False)
    out = preprocessor.fit_transform(df)

    # Exact 11 columns, clean names with zero XGBoost-forbidden chars ([ ] <)
    assert tuple(out.columns) == FINAL_MODEL_FEATURE_COLS
    assert not any(any(ch in col for ch in "[]<") for col in out.columns)
    assert list(out.index) == [10, 25, 40, 55, 70, 99]

    # Row index 10: Air=298, Proc=308, RPM=1500, Torque=40, Wear=10, Type='m'->'M'
    expected_power = 40.0 * (2.0 * math.pi * 1500.0 / 60.0)
    assert math.isclose(out.loc[10, "temp_diff_k"], 10.0, rel_tol=1e-12)
    assert math.isclose(out.loc[10, "power_w"], expected_power, rel_tol=1e-12)
    assert math.isclose(out.loc[10, "wear_torque_min_nm"], 400.0, rel_tol=1e-12)
    assert out.loc[10, "machine_type_M"] == 1.0
    assert out.loc[10, "machine_type_L"] == 0.0
    assert out.loc[10, "machine_type_H"] == 0.0


def test_single_row_inference_keeps_all_three_one_hot_columns() -> None:
    """Even when batch only has 'L', OneHotEncoder must still emit L, M, H."""
    df_train = _sample_df(with_leakage_cols=False)
    one_row = df_train.iloc[[1]].copy()  # Only Type ' L '

    preprocessor = build_ai4i_preprocessor(scale_numeric=True)
    preprocessor.fit(one_row)
    out = preprocessor.transform(one_row)

    assert out.shape == (1, 11)
    assert tuple(out.columns) == FINAL_MODEL_FEATURE_COLS
    assert out["machine_type_L"].iloc[0] == 1.0
    assert out["machine_type_M"].iloc[0] == 0.0
    assert out["machine_type_H"].iloc[0] == 0.0


# -----------------------------------------------------------------------------
# 2. AUTOMATED ANTI-LEAKAGE TESTS (ID, TARGET & TRAIN/TEST SCALING)
# -----------------------------------------------------------------------------

def test_no_target_or_id_leakage() -> None:
    df_dirty = _sample_df(with_leakage_cols=True)
    df_clean = _sample_df(with_leakage_cols=False)

    pipe_dirty = build_ai4i_preprocessor(scale_numeric=False)
    pipe_clean = build_ai4i_preprocessor(scale_numeric=False)

    out_dirty = pipe_dirty.fit_transform(df_dirty)
    out_clean = pipe_clean.fit_transform(df_clean)

    # Presence of IDs, targets, or extra columns must produce bit-identical output
    pd.testing.assert_frame_equal(out_dirty, out_clean)
    assert FORBIDDEN_LEAKAGE_COLS.isdisjoint(set(out_dirty.columns))

    # split_ai4i_features_and_targets must exclude RNF and IDs strictly
    X_raw, y_bin, y_multi = split_ai4i_features_and_targets(df_dirty)
    assert FORBIDDEN_LEAKAGE_COLS.isdisjoint(set(X_raw.columns))
    assert list(y_multi.columns) == ["TWF", "HDF", "PWF", "OSF"]
    assert "RNF" not in y_multi.columns
    assert int(y_bin.sum()) == 3


def test_no_scaling_leakage_between_train_and_test() -> None:
    """StandardScaler stats must depend ONLY on X_train, never on X_test."""
    df = _sample_df(with_leakage_cols=False)
    X_train = df.iloc[:4].copy()
    X_test_extreme = df.iloc[4:].copy()
    X_test_extreme["Torque [Nm]"] = 195.0  # Huge test-only value

    preprocessor = build_ai4i_preprocessor(scale_numeric=True)
    preprocessor.fit(X_train)

    scaler = preprocessor.named_steps["encode_scale"].named_transformers_["num"]
    mean_before = scaler.mean_.copy()
    var_before = scaler.var_.copy()

    # Transform test set with extreme values -> scaler stats must NOT shift
    _ = preprocessor.transform(X_test_extreme)
    assert np.allclose(scaler.mean_, mean_before)
    assert np.allclose(scaler.var_, var_before)

    # Confirm scaler mean for torque_nm equals X_train mean, NOT full-dataset mean
    torque_idx = list(FINAL_MODEL_FEATURE_COLS).index("torque_nm")
    assert math.isclose(scaler.mean_[torque_idx], X_train["Torque [Nm]"].mean(), rel_tol=1e-12)


# -----------------------------------------------------------------------------
# 3. SKLEARN CLONE, JOBLIB SERIALIZATION & CV INTEGRATION
# -----------------------------------------------------------------------------

def test_clone_joblib_and_cv_pipeline_compatibility(tmp_path: Path) -> None:
    df = _sample_df(with_leakage_cols=True)
    X_raw, y_bin, _ = split_ai4i_features_and_targets(df)

    # 1. Verify sklearn.base.clone() works cleanly
    preprocessor = build_ai4i_preprocessor(scale_numeric=True)
    cloned = clone(preprocessor)
    out1 = preprocessor.fit_transform(X_raw)
    out2 = cloned.fit_transform(X_raw)
    pd.testing.assert_frame_equal(out1, out2)

    # 2. Verify joblib save/load produces bit-identical predictions
    model_path = tmp_path / "preprocessor.joblib"
    joblib.dump(preprocessor, model_path)
    loaded = joblib.load(model_path)
    pd.testing.assert_frame_equal(out1, loaded.transform(X_raw))

    # 3. Verify full sklearn Pipeline inside StratifiedKFold CV
    full_pipe = Pipeline(
        steps=[
            ("prep", build_ai4i_preprocessor(scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=200, random_state=42)),
        ]
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    scores = cross_val_score(full_pipe, X_raw, y_bin, cv=cv, scoring="roc_auc")
    assert len(scores) == 3
    assert np.all(np.isfinite(scores))


# -----------------------------------------------------------------------------
# 4. FAIL-CLOSED EDGE CASES & IMMUTABILITY
# -----------------------------------------------------------------------------

def test_transform_before_fit_raises_not_fitted() -> None:
    tf = AI4IPhysicsFeatureTransformer()
    with pytest.raises(NotFittedError):
        tf.transform(_sample_df(with_leakage_cols=False))


def test_edge_cases_fail_closed_and_never_mutate_caller() -> None:
    df_valid = _sample_df(with_leakage_cols=False)
    snapshot_before = df_valid.copy(deep=True)

    tf = AI4IPhysicsFeatureTransformer().fit(df_valid)
    _ = tf.transform(df_valid)
    pd.testing.assert_frame_equal(df_valid, snapshot_before)  # Zero mutation

    # Empty DataFrame
    with pytest.raises(FeatureEngineeringError, match="empty"):
        tf.transform(df_valid.iloc[0:0])

    # Missing required column
    with pytest.raises(FeatureEngineeringError, match="Missing required"):
        tf.transform(df_valid.drop(columns=["Torque [Nm]"]))

    # Duplicate columns
    df_dup = pd.concat([df_valid, df_valid[["Torque [Nm]"]]], axis=1)
    with pytest.raises(FeatureEngineeringError, match="Duplicate column"):
        tf.transform(df_dup)

    # Invalid machine type
    df_bad_type = df_valid.copy()
    df_bad_type.iloc[0, df_bad_type.columns.get_loc("Type")] = "XL"
    with pytest.raises(FeatureEngineeringError, match="Invalid 'Type'"):
        tf.transform(df_bad_type)

    # NaN, Inf, bool, np.bool_, non-numeric string, and overflow
    for bad_val in (float("nan"), float("inf"), True, np.bool_(False), "ERR", 1e308):
        df_bad = df_valid.copy()
        df_bad["Torque [Nm]"] = df_bad["Torque [Nm]"].astype(object)
        df_bad.iloc[0, df_bad.columns.get_loc("Torque [Nm]")] = bad_val
        if bad_val == 1e308:
            df_bad.iloc[0, df_bad.columns.get_loc("Rotational speed [rpm]")] = 1e10
        with pytest.raises(FeatureEngineeringError):
            tf.transform(df_bad)


# -----------------------------------------------------------------------------
# 5. REAL 10,000-ROW UCI AI4I 2020 INTEGRATION & LATENCY BENCHMARK
# -----------------------------------------------------------------------------

def test_real_ai4i_dataset_transforms_cleanly_and_fast() -> None:
    cfg = load_config()
    csv_path = resolve_project_path(cfg["modules"]["ai4i"]["raw_csv_path"])
    if not csv_path.exists():
        pytest.skip("Cached ai4i2020.csv not present locally.")

    df = pd.read_csv(csv_path)
    X_raw, y_bin, y_multi = split_ai4i_features_and_targets(df)

    t0 = time.perf_counter()
    preprocessor = build_ai4i_preprocessor(scale_numeric=True)
    X_out = preprocessor.fit_transform(X_raw)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert X_out.shape == (10000, 11)
    assert tuple(X_out.columns) == FINAL_MODEL_FEATURE_COLS
    assert np.all(np.isfinite(X_out.to_numpy()))
    assert int(y_bin.sum()) == 339
    assert list(y_multi.columns) == ["TWF", "HDF", "PWF", "OSF"]
    assert elapsed_ms < 250.0, f"Feature pipeline too slow: {elapsed_ms:.1f} ms"