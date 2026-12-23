"""
===============================================================================
FILE: src/pipelines/ai4i/features.py
PHASE: Phase 2 — Step 3 (Leakage-Free Physics Feature Engineering & Preprocessor)
SRS ALIGNMENT: FR-03 (Physics Features), NFR-02 (Reproducibility),
               RSK-01 (Zero Target/ID/Scaling Data Leakage)
===============================================================================

PURPOSE (What this file does):
    Provides the single source of truth for Module 1 (UCI AI4I 2020) feature
    engineering, target separation, and scikit-learn preprocessing:
        1. `AI4IPhysicsFeatureTransformer`:
           A stateless, scikit-learn compatible transformer (`BaseEstimator`,
           `TransformerMixin`) that:
             - Strictly allowlists ONLY the 6 legitimate raw inputs (`Type` +
               5 physical sensors), automatically dropping IDs (`UDI`,
               `Product ID`), target flags (`Machine failure`, `TWF`–`RNF`),
               and any unknown extra columns (zero target/ID leakage).
             - Computes 3 exact, division-free mechanical physics features:
                 * `temp_diff_k`        = Process temp - Air temp (HDF signal)
                 * `power_w`            = Torque * (2 * pi * RPM / 60) (PWF signal)
                 * `wear_torque_min_nm` = Tool wear * Torque (OSF signal)
             - Emits XGBoost- & SHAP-safe column names (no `[`, `]`, or `<`).
        2. `build_ai4i_preprocessor(scale_numeric=...)`:
           Wraps physics engineering + fixed-category `OneHotEncoder(["L","M","H"])`
           + optional `StandardScaler()` inside a scikit-learn `Pipeline` so
           scaling statistics (`mean_`, `var_`) are fit STRICTLY on `X_train`
           inside each CV fold (zero scaling leakage).
             - `scale_numeric=True`  -> for Logistic Regression & Isolation Forest
             - `scale_numeric=False` -> for Tree models (Random Forest, XGBoost)
               so TreeSHAP explanations stay in real physical units (Watts, Nm).
        3. `split_ai4i_features_and_targets(df)`:
           Cleanly separates allowlisted `X_raw`, binary `y_binary`, and the
           4 predictable multi-label modes (`TWF`, `HDF`, `PWF`, `OSF`),
           explicitly excluding unpredictable random failures (`RNF`).

FAIL-CLOSED EDGE CASES HANDLED:
    - Non-DataFrame, empty DataFrame, missing required columns, or duplicate headers
    - `NaN`, `+Inf`, `-Inf`, Python `bool`, NumPy `np.bool_`, or non-numeric strings
      (if a caller accidentally bypasses `sensor_health.py`, this refuses to
      silently emit corrupted features)
    - Missing or unknown `Type` values (with lowercase/whitespace normalization)
    - Floating-point overflow in derived products (`torque * rpm`)
    - Non-contiguous DataFrame indices (preserved cleanly across CV folds)
    - Caller's original DataFrame is NEVER mutated in-place
    - Full `sklearn.base.clone()` and `joblib` serialization compatibility

INPUTS:
    - Canonical pandas DataFrame validated by `validator.py` & `sensor_health.py`

OUTPUTS:
    - Clean 11-column `float64` pandas DataFrame (8 numeric + 3 one-hot type cols)

HOW TO TEST (from project root with .venv activated):
    pytest tests/test_ai4i_features.py -v
===============================================================================
"""

import logging
import math
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

# Library-level logger only (never call logging.basicConfig inside src/ modules)
logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# 1. EXPLICIT EXCEPTION & CANONICAL MODULE 1 FEATURE / TARGET CONTRACTS
# -----------------------------------------------------------------------------

class FeatureEngineeringError(ValueError):
    """Raised when input telemetry violates AI4I feature engineering contracts."""


RAW_TYPE_COL = "Type"

# Maps raw canonical UCI headers -> clean XGBoost/SHAP-safe snake_case names
RAW_NUMERIC_COLUMN_MAP: Dict[str, str] = {
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}

REQUIRED_INPUT_COLS: Tuple[str, ...] = (RAW_TYPE_COL,) + tuple(
    RAW_NUMERIC_COLUMN_MAP.keys()
)

# Targets locked per Phase 1 EDA policy: RNF is random noise -> excluded from ML targets
BINARY_TARGET_COL = "Machine failure"
MULTILABEL_TARGET_COLS: Tuple[str, ...] = ("TWF", "HDF", "PWF", "OSF")
EXCLUDED_NOISE_TARGET_COL = "RNF"

# Columns that MUST NEVER leak into model inputs
FORBIDDEN_LEAKAGE_COLS = frozenset(
    {
        "UDI",
        "UID",
        "Product ID",
        "product_id",
        BINARY_TARGET_COL,
        *MULTILABEL_TARGET_COLS,
        EXCLUDED_NOISE_TARGET_COL,
    }
)

# Fixed category order guarantees identical columns even if a small batch lacks 'H'
ALLOWED_MACHINE_TYPES: Tuple[str, ...] = ("L", "M", "H")

ENGINEERED_NUMERIC_COLS: Tuple[str, ...] = (
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "temp_diff_k",
    "power_w",
    "wear_torque_min_nm",
)

FINAL_MODEL_FEATURE_COLS: Tuple[str, ...] = ENGINEERED_NUMERIC_COLS + (
    "machine_type_L",
    "machine_type_M",
    "machine_type_H",
)

# Precomputed conversion constant: omega [rad/s] = RPM * (2 * pi / 60)
_TWO_PI_OVER_60: float = (2.0 * math.pi) / 60.0


# -----------------------------------------------------------------------------
# 2. STATELESS PHYSICS FEATURE TRANSFORMER (SCIKIT-LEARN COMPATIBLE)
# -----------------------------------------------------------------------------

class AI4IPhysicsFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Stateless scikit-learn transformer that extracts allowlisted AI4I inputs
    and computes exact mechanical physics features with zero data leakage.

    Why stateless (`fit` learns zero dataset stats):
        Every physics formula (`temp_diff_k`, `power_w`, `wear_torque_min_nm`)
        depends ONLY on that individual row's own sensor readings — never on
        batch averages or other rows. Therefore a single live API row produces
        the exact same feature values as a 10,000-row training batch.
    """

    def __init__(self, strict_categories: bool = True) -> None:
        # Scikit-learn clone() rule: store init parameters verbatim without mutation
        self.strict_categories = strict_categories

    def _validate_input_structure(self, X: pd.DataFrame) -> None:
        """Fail fast on wrong type, empty DataFrame, duplicate headers, or missing cols."""
        if not isinstance(X, pd.DataFrame):
            raise FeatureEngineeringError(
                f"Expected a pandas DataFrame, got {type(X).__name__}."
            )
        if X.empty:
            raise FeatureEngineeringError(
                "Input DataFrame is empty (0 rows); cannot compute physics features."
            )
        if X.columns.duplicated().any():
            dups = X.columns[X.columns.duplicated()].tolist()
            raise FeatureEngineeringError(
                f"Duplicate column names detected in input DataFrame: {dups}"
            )
        missing = [col for col in REQUIRED_INPUT_COLS if col not in X.columns]
        if missing:
            raise FeatureEngineeringError(
                f"Missing required AI4I input columns: {missing} | "
                f"Available: {list(X.columns)}"
            )

    def fit(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
    ) -> "AI4IPhysicsFeatureTransformer":
        """Validate input contract and record scikit-learn fitted metadata."""
        self._validate_input_structure(X)
        self.feature_names_in_ = np.asarray(REQUIRED_INPUT_COLS, dtype=object)
        self.n_features_in_ = len(REQUIRED_INPUT_COLS)
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Compute clean allowlisted + physics features without mutating `X`.

        Raises:
            NotFittedError: If called before `fit()`.
            FeatureEngineeringError: On invalid `Type`, bools, NaN/Inf,
                non-numeric strings, or float overflow.
        """
        check_is_fitted(self, "is_fitted_")
        self._validate_input_structure(X)

        # Log if caller passed forbidden ID/target columns (we drop them safely)
        present_forbidden = sorted(FORBIDDEN_LEAKAGE_COLS.intersection(X.columns))
        if present_forbidden:
            logger.debug(
                "Allowlist dropped forbidden ID/target columns before feature creation: %s",
                present_forbidden,
            )

        # 1. Validate & normalize categorical machine type
        raw_type = X[RAW_TYPE_COL]
        if raw_type.isna().any():
            raise FeatureEngineeringError(
                "Column 'Type' contains missing/NaN values."
            )
        clean_type = raw_type.astype(str).str.strip().str.upper()
        if self.strict_categories:
            invalid_types = sorted(set(clean_type.unique()) - set(ALLOWED_MACHINE_TYPES))
            if invalid_types:
                raise FeatureEngineeringError(
                    f"Invalid 'Type' values: {invalid_types}; expected {list(ALLOWED_MACHINE_TYPES)}."
                )

        # 2. Extract numeric sensor arrays cleanly (C-vectorized fast path)
        numeric_arrays: Dict[str, np.ndarray] = {}
        for raw_col, clean_col in RAW_NUMERIC_COLUMN_MAP.items():
            series = X[raw_col]

            if pd.api.types.is_bool_dtype(series):
                raise FeatureEngineeringError(
                    f"Column {raw_col!r} has boolean dtype; expected finite numeric readings."
                )

            if pd.api.types.is_numeric_dtype(series):
                arr = series.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
            else:
                # Guard object columns against embedded Python/NumPy bools
                raw_vals = series.tolist()
                if any(isinstance(v, (bool, np.bool_)) for v in raw_vals):
                    raise FeatureEngineeringError(
                        f"Column {raw_col!r} contains boolean values; expected finite floats."
                    )
                coerced = pd.to_numeric(series, errors="coerce")
                arr = coerced.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)

            if not np.all(np.isfinite(arr)):
                raise FeatureEngineeringError(
                    f"Column {raw_col!r} contains NaN, Inf, or non-numeric values. "
                    "Filter rows via sensor_health.py before feature engineering."
                )
            numeric_arrays[clean_col] = arr

        # 3. Compute exact, division-free mechanical physics features in C/SIMD
        temp_diff_k = numeric_arrays["process_temp_k"] - numeric_arrays["air_temp_k"]
        power_w = numeric_arrays["torque_nm"] * (
            numeric_arrays["rotational_speed_rpm"] * _TWO_PI_OVER_60
        )
        wear_torque_min_nm = (
            numeric_arrays["tool_wear_min"] * numeric_arrays["torque_nm"]
        )

        # Catch float64 overflow (e.g. extreme unguarded inputs multiplying to Inf)
        for feat_name, derived_arr in (
            ("temp_diff_k", temp_diff_k),
            ("power_w", power_w),
            ("wear_torque_min_nm", wear_torque_min_nm),
        ):
            if not np.all(np.isfinite(derived_arr)):
                raise FeatureEngineeringError(
                    f"Derived physics feature {feat_name!r} produced non-finite values (overflow)."
                )

        # Build fresh output DataFrame preserving caller's exact index (for CV joins)
        return pd.DataFrame(
            {
                "machine_type": clean_type.to_numpy(),
                "air_temp_k": numeric_arrays["air_temp_k"],
                "process_temp_k": numeric_arrays["process_temp_k"],
                "rotational_speed_rpm": numeric_arrays["rotational_speed_rpm"],
                "torque_nm": numeric_arrays["torque_nm"],
                "tool_wear_min": numeric_arrays["tool_wear_min"],
                "temp_diff_k": temp_diff_k,
                "power_w": power_w,
                "wear_torque_min_nm": wear_torque_min_nm,
            },
            index=X.index,
        )

    def get_feature_names_out(
        self, input_features: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Return deterministic output column names for scikit-learn Pipeline chaining."""
        return np.asarray(("machine_type",) + ENGINEERED_NUMERIC_COLS, dtype=object)


# -----------------------------------------------------------------------------
# 3. PIPELINE FACTORY & CLEAN TARGET SPLITTER
# -----------------------------------------------------------------------------

def build_ai4i_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """
    Build the leakage-free Module 1 preprocessing Pipeline.

    Args:
        scale_numeric:
            - True  -> Apply `StandardScaler()` to all 8 numeric features
              (recommended for Logistic Regression & Isolation Forest).
            - False -> Leave numeric features in real physical units
              (recommended for Random Forest & XGBoost so TreeSHAP values
              display meaningful units like Watts, Kelvin, and Nm).

    Returns:
        Scikit-learn `Pipeline` configured to output a clean 11-column pandas
        DataFrame with XGBoost-safe column names (`FINAL_MODEL_FEATURE_COLS`).
    """
    numeric_step = StandardScaler() if scale_numeric else "passthrough"
    categorical_step = OneHotEncoder(
        categories=[list(ALLOWED_MACHINE_TYPES)],
        sparse_output=False,
        handle_unknown="ignore",
        dtype=np.float64,
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_step, list(ENGINEERED_NUMERIC_COLS)),
            ("cat", categorical_step, ["machine_type"]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    preprocessor = Pipeline(
        steps=[
            ("physics", AI4IPhysicsFeatureTransformer(strict_categories=True)),
            ("encode_scale", column_transformer),
        ]
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def split_ai4i_features_and_targets(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Split a validated training DataFrame into `(X_raw, y_binary, y_multilabel)`.

    Guarantees:
        - `X_raw` contains ONLY the 6 allowlisted input columns (zero ID/target leakage).
        - `y_binary` is the integer `Machine failure` Series (0/1).
        - `y_multilabel` contains ONLY `["TWF", "HDF", "PWF", "OSF"]` (`RNF` excluded).
        - Returns defensive copies so downstream ops never mutate the input DataFrame.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise FeatureEngineeringError("Expected a non-empty pandas DataFrame for target split.")

    needed = list(REQUIRED_INPUT_COLS) + [BINARY_TARGET_COL] + list(MULTILABEL_TARGET_COLS)
    missing = [col for col in needed if col not in df.columns]
    if missing:
        raise FeatureEngineeringError(
            f"Missing required columns for training split: {missing}"
        )

    X_raw = df.loc[:, list(REQUIRED_INPUT_COLS)].copy()
    y_binary = pd.to_numeric(df[BINARY_TARGET_COL], errors="coerce")
    if y_binary.isna().any() or not set(y_binary.unique()).issubset({0, 1}):
        raise FeatureEngineeringError(
            f"Binary target {BINARY_TARGET_COL!r} must contain strictly 0 or 1."
        )
    y_binary = y_binary.astype(np.int64)

    y_multilabel = df.loc[:, list(MULTILABEL_TARGET_COLS)].copy()
    for col in MULTILABEL_TARGET_COLS:
        coerced = pd.to_numeric(y_multilabel[col], errors="coerce")
        if coerced.isna().any() or not set(coerced.unique()).issubset({0, 1}):
            raise FeatureEngineeringError(
                f"Multi-label target {col!r} must contain strictly 0 or 1."
            )
        y_multilabel[col] = coerced.astype(np.int64)

    return X_raw, y_binary, y_multilabel