"""Optuna hyperparameter tuning objectives for LightGBM, XGBoost, and CatBoost."""

import numpy as np
import optuna
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from .config import N_FOLDS_OPTUNA, CAT_COLS, USE_GPU_XGB, USE_GPU_CAT


def objective_lgb(trial, X, y) -> float:
    params = {
        "objective": "binary",
        "metric": "auc",
        "verbosity": -1,
        "random_state": 42,
        "n_estimators": 3000,
        "n_jobs": -1,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 30, 120),
        "max_depth": trial.suggest_int("max_depth", 4, 8),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 100),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
    }
    cv = StratifiedKFold(n_splits=N_FOLDS_OPTUNA, shuffle=True, random_state=42)
    scores = []
    for tr_i, va_i in cv.split(X, y):
        m = lgb.LGBMClassifier(**params)
        m.fit(
            X.iloc[tr_i], y[tr_i],
            eval_set=[(X.iloc[va_i], y[va_i])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        scores.append(roc_auc_score(y[va_i], m.predict_proba(X.iloc[va_i])[:, 1]))
    return np.mean(scores)


def objective_xgb(trial, X, y) -> float:
    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "random_state": 42,
        "tree_method": "hist",
        "enable_categorical": True,
        "n_estimators": 3000,
        "n_jobs": -1,
        "early_stopping_rounds": 50,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "max_depth": trial.suggest_int("max_depth", 4, 8),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 2.0),
    }
    if USE_GPU_XGB:
        params["device"] = "cuda"
    cv = StratifiedKFold(n_splits=N_FOLDS_OPTUNA, shuffle=True, random_state=42)
    scores = []
    for tr_i, va_i in cv.split(X, y):
        m = xgb.XGBClassifier(**params)
        m.fit(X.iloc[tr_i], y[tr_i], eval_set=[(X.iloc[va_i], y[va_i])], verbose=False)
        scores.append(roc_auc_score(y[va_i], m.predict_proba(X.iloc[va_i])[:, 1]))
    return np.mean(scores)


def objective_cat(trial, X, y) -> float:
    cat_idx = [X.columns.get_loc(c) for c in CAT_COLS]
    params = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "verbose": False,
        "early_stopping_rounds": 50,
        "bootstrap_type": "Bernoulli",
        "iterations": trial.suggest_int("iterations", 500, 4000),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
        "depth": trial.suggest_int("depth", 4, 10),
        "subsample": trial.suggest_float("subsample", 0.4, 1.0),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-4, 20.0, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 50),
        "random_strength": trial.suggest_float("random_strength", 0.0, 5.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 5.0),
    }
    if USE_GPU_CAT:
        params["task_type"] = "GPU"
    cv = StratifiedKFold(n_splits=N_FOLDS_OPTUNA, shuffle=True, random_state=42)
    scores = []
    for tr_i, va_i in cv.split(X, y):
        m = CatBoostClassifier(**params)
        m.fit(
            X.iloc[tr_i], y[tr_i],
            cat_features=cat_idx,
            eval_set=(X.iloc[va_i], y[va_i]),
            use_best_model=True,
        )
        scores.append(roc_auc_score(y[va_i], m.predict_proba(X.iloc[va_i])[:, 1]))
    return np.mean(scores)


def run_optuna(X, y) -> tuple[dict, dict, dict]:
    """Run Optuna tuning for all three GBM models. Returns (lgb_params, xgb_params, cat_params)."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=42)

    print(f"\nOptuna: LightGBM ({N_FOLDS_OPTUNA}-fold)")
    study_lgb = optuna.create_study(direction="maximize", sampler=sampler)
    study_lgb.optimize(lambda t: objective_lgb(t, X, y), n_trials=15)
    print(f"  Best LGB AUC: {study_lgb.best_value:.5f}")
    lgb_best = {
        **study_lgb.best_params,
        "objective": "binary", "metric": "auc", "verbosity": -1,
        "n_estimators": 5000, "n_jobs": -1,
    }

    print(f"\nOptuna: XGBoost ({N_FOLDS_OPTUNA}-fold)")
    study_xgb = optuna.create_study(direction="maximize", sampler=sampler)
    study_xgb.optimize(lambda t: objective_xgb(t, X, y), n_trials=15)
    print(f"  Best XGB AUC: {study_xgb.best_value:.5f}")
    xgb_best = {
        **study_xgb.best_params,
        "objective": "binary:logistic", "eval_metric": "auc",
        "tree_method": "hist", "enable_categorical": True,
        "n_estimators": 5000, "early_stopping_rounds": 100, "n_jobs": -1,
    }
    if USE_GPU_XGB:
        xgb_best["device"] = "cuda"

    print(f"\nOptuna: CatBoost ({N_FOLDS_OPTUNA}-fold)")
    study_cat = optuna.create_study(direction="maximize", sampler=sampler)
    study_cat.optimize(lambda t: objective_cat(t, X, y), n_trials=15)
    print(f"  Best CAT AUC: {study_cat.best_value:.5f}")
    cat_best = {
        **study_cat.best_params,
        "loss_function": "Logloss", "eval_metric": "AUC",
        "verbose": False, "early_stopping_rounds": 100,
        "bootstrap_type": "Bernoulli",
    }
    if USE_GPU_CAT:
        cat_best["task_type"] = "GPU"

    return lgb_best, xgb_best, cat_best
