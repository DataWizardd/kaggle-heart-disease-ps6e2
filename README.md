# Predicting Heart Disease - Kaggle Playground Series S6E2

Kaggle Playground Series Season 6 Episode 2 솔루션. 합성 데이터 기반 심장 질환 예측 (ROC AUC 평가).

## Results

| Version | Strategy | Public LB |
|---------|----------|-----------|
| v1 | Baseline 3-model ensemble (10-fold) | 0.95346 |
| v2 | 15-fold stacking + feature engineering | 0.95345 |
| v3 | Optuna 30 trials + 10-fold ensemble | - |
| v4 | Optuna 50 trials + 15-fold + 3-seed + rank avg | - |
| v5 | Optuna 15 trials + 10-fold + 2-seed + GPU | 0.95357 |
| v6 | UCI merge + 20+ FE + MLP + weight-optimized ensemble | (pending) |

1st Place Score: **0.95408**

## Project Structure

```
playground-series-s6e2/
├── data/                  # Competition CSV files
│   ├── train.csv
│   ├── test.csv
│   ├── sample_submission.csv
│   └── heart.csv          # (Optional) UCI original dataset
├── src/
│   ├── config.py          # Paths, hyperparameters, constants
│   ├── data.py            # Data loading, feature engineering, preprocessing
│   ├── models.py          # PyTorch MLP definition
│   ├── tuning.py          # Optuna hyperparameter search
│   └── ensemble.py        # Multi-seed training & weight optimization
├── outputs/               # Generated submissions & params
├── run.py                 # Main entry point
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download competition data
kaggle competitions download -c playground-series-s6e2 -p data/ --unzip

# (Optional) Download UCI original data for merging
kaggle datasets download -d fedesoriano/heart-failure-prediction -p data/ --unzip

# Run full pipeline
python run.py

# Skip Optuna tuning (faster, uses default params)
python run.py --skip-tuning

# CPU-only (skip MLP)
python run.py --no-mlp

# Auto-submit to Kaggle
python run.py --submit
```

## Approach

### Models
- **LightGBM** - GBDT with Optuna-tuned hyperparameters
- **XGBoost** - Histogram-based with GPU support
- **CatBoost** - Native categorical feature handling
- **MLP** (PyTorch) - 3-layer neural network with BatchNorm + GELU + Dropout

### Feature Engineering (20+ features)
- **Cardiac fitness**: HR reserve, HR utilization, HR/age ratio
- **Risk scoring**: Composite risk flag from thallium, vessel count, angina, chest pain type
- **Interactions**: ST depression x slope, cholesterol/age, BP/age, HR/BP ratios
- **Binary flags**: Elderly, high cholesterol, high BP, silent angina, multi-vessel disease
- **Transforms**: Polynomial (age^2, maxHR^2, ST^2), log transforms

### Ensemble Strategy
1. **Optuna** hyperparameter tuning (15 trials x 5-fold CV per model)
2. **Multi-seed** training (2 seeds x 10-fold = 20 folds per model)
3. **Scipy Nelder-Mead** weight optimization across model OOF predictions

### Key Insights
- Synthetic data artifacts make heavy feature engineering risky (v2 scored lower than v1)
- Rank-based averaging is more robust than probability averaging for AUC metric
- Optuna with even 15 trials provides meaningful improvement over defaults
- UCI original data merge provides marginal benefit (~746 extra rows)

## Dataset

- **Train**: ~630,000 rows, 13 features (synthetic, generated from deep learning model)
- **Target**: Heart Disease (Absence/Presence) → binary classification
- **Metric**: ROC AUC
- **Source**: [Kaggle Competition](https://www.kaggle.com/competitions/playground-series-s6e2)

## Competition Info

- **Timeline**: February 1 - 28, 2026
- **Team Size**: Max 3
- **Submissions**: 5/day
