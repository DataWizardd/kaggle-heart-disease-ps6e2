"""Global configuration for the Heart Disease prediction pipeline."""

import torch
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SUB_PATH = DATA_DIR / "sample_submission.csv"
ORIG_PATH = DATA_DIR / "heart.csv"  # Optional UCI original dataset

# ── Training ─────────────────────────────────────────────────────────────────
N_FOLDS_OPTUNA = 5
N_FOLDS_FINAL = 10
N_OPTUNA_TRIALS = 15
RANDOM_SEEDS = [42, 123]

# ── Device ───────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_GPU_XGB = DEVICE == "cuda"
USE_GPU_CAT = DEVICE == "cuda"

# ── Feature columns ─────────────────────────────────────────────────────────
CAT_COLS = [
    "Sex", "Chest pain type", "FBS over 120", "EKG results",
    "Exercise angina", "Slope of ST", "Thallium",
]

NUMERIC_COLS = [
    "Age", "BP", "Cholesterol", "Max HR", "ST depression",
    "Slope of ST", "Number of vessels fluro", "Thallium",
    "FBS over 120", "EKG results", "Exercise angina", "Sex",
    "Chest pain type",
]

# ── Original UCI data column mapping ─────────────────────────────────────────
ORIG_COL_MAP = {
    "Age": "Age",
    "Sex": "Sex",
    "ChestPainType": "Chest pain type",
    "RestingBP": "BP",
    "Cholesterol": "Cholesterol",
    "FastingBS": "FBS over 120",
    "RestingECG": "EKG results",
    "MaxHR": "Max HR",
    "ExerciseAngina": "Exercise angina",
    "Oldpeak": "ST depression",
    "ST_Slope": "Slope of ST",
    "HeartDisease": "Target",
}
