"""Data loading, feature engineering, and preprocessing."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from .config import (
    CAT_COLS, NUMERIC_COLS, ORIG_COL_MAP,
    TRAIN_PATH, TEST_PATH, SUB_PATH, ORIG_PATH,
)


# ── Original UCI data encoding ───────────────────────────────────────────────

def _encode_original(df: pd.DataFrame) -> pd.DataFrame:
    """Convert UCI original dataset categorical strings to competition integers."""
    d = df.copy()
    mappings = {
        "Sex": {"M": 1, "F": 0},
        "ChestPainType": {"TA": 1, "ATA": 2, "NAP": 3, "ASY": 4},
        "RestingECG": {"Normal": 0, "ST": 1, "LVH": 2},
        "ExerciseAngina": {"Y": 1, "N": 0},
        "ST_Slope": {"Up": 1, "Flat": 2, "Down": 3},
    }
    for col, mapping in mappings.items():
        if col in d.columns and d[col].dtype == object:
            d[col] = d[col].map(mapping)
    return d


# ── Data loading ─────────────────────────────────────────────────────────────

def load_data(use_original: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load competition data and optionally merge UCI original dataset."""
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sub = pd.read_csv(SUB_PATH)

    if use_original and ORIG_PATH.exists():
        orig = pd.read_csv(ORIG_PATH)
        orig = _encode_original(orig)
        orig = orig.rename(columns=ORIG_COL_MAP)
        orig["Heart Disease"] = orig["Target"].map({0: "Absence", 1: "Presence"})
        orig = orig.drop(columns=["Target"], errors="ignore")
        orig["id"] = -1
        orig = orig[orig["Cholesterol"] > 0]
        orig = orig.dropna(subset=[c for c in CAT_COLS + ["BP", "Max HR"] if c in orig.columns])
        shared = [c for c in train.columns if c in orig.columns]
        orig = orig[shared]
        train = pd.concat([train, orig], ignore_index=True)
        print(f"Original data merged: +{len(orig)} rows -> total {len(train)}")
    elif use_original:
        print("Original data not found, using competition data only")

    return train, test, sub


# ── Feature engineering ──────────────────────────────────────────────────────

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generate clinically motivated features."""
    d = df.copy()

    # Force numeric (handles mixed types after UCI merge)
    for col in NUMERIC_COLS:
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce")

    # Cardiac fitness indicators
    d["HR_reserve"] = (220 - d["Age"]) - d["Max HR"]
    d["HR_age_ratio"] = d["Max HR"] / (d["Age"] + 1e-6)
    d["HR_util"] = d["Max HR"] / (220 - d["Age"] + 1e-6)

    # Risk accumulator
    d["risk_score"] = (
        (d["Thallium"] == 7).astype(int)
        + (d["Number of vessels fluro"] > 0).astype(int)
        + (d["Exercise angina"] == 1).astype(int)
        + (d["Chest pain type"] == 4).astype(int)
    )

    # Interaction features
    d["ST_slope_prod"] = d["ST depression"] * d["Slope of ST"]
    d["Chol_age"] = d["Cholesterol"] / (d["Age"] + 1e-6)
    d["BP_age"] = d["BP"] / (d["Age"] + 1e-6)
    d["HR_BP_ratio"] = d["Max HR"] / (d["BP"] + 1e-6)
    d["Chol_BP"] = d["Cholesterol"] / (d["BP"] + 1e-6)
    d["ST_HR"] = d["ST depression"] / (d["Max HR"] + 1e-6)
    d["Age_risk"] = d["Age"] * d["risk_score"]
    d["Thal_vessels"] = d["Thallium"] * d["Number of vessels fluro"]

    # Binary flags
    d["is_elderly"] = (d["Age"] > 60).astype(int)
    d["is_high_chol"] = (d["Cholesterol"] > 240).astype(int)
    d["is_high_BP"] = (d["BP"] > 140).astype(int)
    d["silent_angina"] = ((d["Exercise angina"] == 0) & (d["ST depression"] > 1)).astype(int)
    d["multi_vessel"] = (d["Number of vessels fluro"] >= 2).astype(int)

    # Polynomial & log transforms
    d["Age_sq"] = d["Age"] ** 2
    d["MaxHR_sq"] = d["Max HR"] ** 2
    d["ST_sq"] = d["ST depression"] ** 2
    d["log_Chol"] = np.log1p(d["Cholesterol"].clip(lower=0))
    d["log_BP"] = np.log1p(d["BP"].clip(lower=0))
    d["log_ST"] = np.log1p(d["ST depression"].clip(lower=0))

    return d


# ── Preprocessing ────────────────────────────────────────────────────────────

def preprocess(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, list[str]]:
    """
    Returns:
        X_gbm, X_test_gbm  - DataFrames for GBM models (category dtype)
        X_mlp, X_test_mlp   - DataFrames for MLP (scaled numeric)
        y                   - target array
        features            - list of feature names
    """
    train = train.copy()
    train["Target"] = train["Heart Disease"].map({"Absence": 0, "Presence": 1})
    y = train["Target"].values

    train = add_features(train)
    test = add_features(test)

    drop_cols = ["id", "Heart Disease", "Target"]
    features = [c for c in train.columns if c not in drop_cols]

    X = train[features].copy()
    X_test = test[features].copy()

    # GBM: category dtype
    X_gbm = X.copy()
    X_test_gbm = X_test.copy()
    for col in CAT_COLS:
        X_gbm[col] = X_gbm[col].fillna(-1).astype(int).astype("category")
        X_test_gbm[col] = X_test_gbm[col].fillna(-1).astype(int).astype("category")

    # MLP: ordinal encoding + standard scaling
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    scaler = StandardScaler()
    X_mlp = X.copy().fillna(0)
    X_test_mlp = X_test.copy().fillna(0)
    X_mlp[CAT_COLS] = enc.fit_transform(X_mlp[CAT_COLS])
    X_test_mlp[CAT_COLS] = enc.transform(X_test_mlp[CAT_COLS])
    X_mlp = pd.DataFrame(scaler.fit_transform(X_mlp), columns=features)
    X_test_mlp = pd.DataFrame(scaler.transform(X_test_mlp), columns=features)

    return X_gbm, X_test_gbm, X_mlp, X_test_mlp, y, features
