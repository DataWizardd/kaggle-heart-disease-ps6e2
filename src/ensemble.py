"""Multi-seed training and weighted ensemble optimization."""

import time
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize
from scipy.stats import rankdata

from .config import CAT_COLS, N_FOLDS_FINAL, RANDOM_SEEDS
from .models import train_mlp_fold


def train_all_models(
    X_gbm, X_test_gbm, X_mlp, X_test_mlp, y,
    lgb_params, xgb_params, cat_params,
    seeds=None, use_mlp=True,
):
    """
    Train LGB + XGB + CatBoost (+ optional MLP) across multiple seeds.
    Returns dict with 'oof_*' and 'test_*' arrays for each model.
    """
    if seeds is None:
        seeds = RANDOM_SEEDS
    cat_idx = [X_gbm.columns.get_loc(c) for c in CAT_COLS]
    n = len(y)
    n_test = len(X_test_gbm)

    model_names = ["lgb", "xgb", "cat"]
    if use_mlp:
        model_names.append("mlp")

    oof_all = {name: [] for name in model_names}
    test_all = {name: [] for name in model_names}

    for seed in seeds:
        print(f"\n{'='*50}\nSeed {seed}")
        skf = StratifiedKFold(n_splits=N_FOLDS_FINAL, shuffle=True, random_state=seed)

        oof = {name: np.zeros(n) for name in model_names}
        test = {name: np.zeros(n_test) for name in model_names}

        lp = {**lgb_params, "random_state": seed}
        xp = {**xgb_params, "random_state": seed}
        cp = {**cat_params, "random_seed": seed}

        for fold, (tr_i, va_i) in enumerate(skf.split(X_gbm, y)):
            t0 = time.time()
            Xtr_g, ytr = X_gbm.iloc[tr_i], y[tr_i]
            Xva_g, yva = X_gbm.iloc[va_i], y[va_i]

            # LightGBM
            m = lgb.LGBMClassifier(**lp)
            m.fit(Xtr_g, ytr, eval_set=[(Xva_g, yva)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            oof["lgb"][va_i] = m.predict_proba(Xva_g)[:, 1]
            test["lgb"] += m.predict_proba(X_test_gbm)[:, 1] / N_FOLDS_FINAL

            # XGBoost
            m = xgb.XGBClassifier(**xp)
            m.fit(Xtr_g, ytr, eval_set=[(Xva_g, yva)], verbose=False)
            oof["xgb"][va_i] = m.predict_proba(Xva_g)[:, 1]
            test["xgb"] += m.predict_proba(X_test_gbm)[:, 1] / N_FOLDS_FINAL

            # CatBoost
            m = CatBoostClassifier(**cp)
            m.fit(Xtr_g, ytr, cat_features=cat_idx,
                  eval_set=(Xva_g, yva), use_best_model=True)
            oof["cat"][va_i] = m.predict_proba(Xva_g)[:, 1]
            test["cat"] += m.predict_proba(X_test_gbm)[:, 1] / N_FOLDS_FINAL

            # MLP
            if use_mlp:
                Xtr_m = X_mlp.iloc[tr_i]
                Xva_m = X_mlp.iloc[va_i]
                oof_f, test_f = train_mlp_fold(Xtr_m, ytr, Xva_m, yva, X_test_mlp, seed=seed + fold)
                oof["mlp"][va_i] = oof_f
                test["mlp"] += test_f / N_FOLDS_FINAL

            elapsed = time.time() - t0
            aucs = "  ".join(
                f"{name}={roc_auc_score(yva, oof[name][va_i]):.4f}" for name in model_names
            )
            print(f"  Fold {fold+1:2d}/{N_FOLDS_FINAL} ({elapsed:.0f}s)  {aucs}")

        for name in model_names:
            print(f"  {name.upper()} OOF AUC: {roc_auc_score(y, oof[name]):.5f}")
            oof_all[name].append(oof[name])
            test_all[name].append(test[name])

    # Average across seeds
    result = {}
    for name in model_names:
        result[f"oof_{name}"] = np.mean(oof_all[name], axis=0)
        result[f"test_{name}"] = np.mean(test_all[name], axis=0)
        print(f"\nFinal {name.upper()} AUC (avg {len(seeds)} seeds): "
              f"{roc_auc_score(y, result[f'oof_{name}']):.5f}")

    return result


def optimize_weights(oofs: list[np.ndarray], tests: list[np.ndarray], y: np.ndarray, names: list[str]):
    """Find optimal ensemble weights using Nelder-Mead optimization."""
    def neg_auc(w):
        w = np.abs(w) / (np.abs(w).sum() + 1e-9)
        blend = sum(wi * oof for wi, oof in zip(w, oofs))
        return -roc_auc_score(y, blend)

    n = len(oofs)
    res = minimize(neg_auc, [1.0 / n] * n, method="Nelder-Mead",
                   options={"maxiter": 10000, "xatol": 1e-7, "fatol": 1e-7})
    w = np.abs(res.x) / np.abs(res.x).sum()

    print("\nOptimized weights: " + "  ".join(f"{n}={v:.3f}" for n, v in zip(names, w)))
    final_oof = sum(wi * oof for wi, oof in zip(w, oofs))
    final_test = sum(wi * test for wi, test in zip(w, tests))
    print(f"Ensemble OOF AUC: {roc_auc_score(y, final_oof):.5f}")

    return final_test


def rank_average(predictions_list: list[np.ndarray]) -> np.ndarray:
    """Rank-based averaging (monotone, AUC-preserving)."""
    n = len(predictions_list[0])
    return np.mean([rankdata(p) / n for p in predictions_list], axis=0)
