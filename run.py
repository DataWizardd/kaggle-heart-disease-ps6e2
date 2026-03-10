"""
Heart Disease Prediction - Kaggle Playground Series S6E2
Main entry point for training and generating submissions.

Usage:
    python run.py                 # Full pipeline (Optuna + multi-seed ensemble)
    python run.py --skip-tuning   # Skip Optuna, use default params
    python run.py --no-mlp        # Skip MLP model (faster, CPU-friendly)
    python run.py --submit        # Auto-submit to Kaggle after training
"""

import argparse
import json
import time

from src.config import OUTPUT_DIR, DEVICE, N_FOLDS_FINAL, RANDOM_SEEDS
from src.data import load_data, preprocess
from src.tuning import run_optuna
from src.ensemble import train_all_models, optimize_weights


DEFAULT_LGB = {
    "objective": "binary", "metric": "auc", "verbosity": -1,
    "n_estimators": 3000, "n_jobs": -1,
    "learning_rate": 0.03, "num_leaves": 50, "max_depth": 6,
    "min_child_samples": 30, "subsample": 0.8, "colsample_bytree": 0.8,
    "reg_alpha": 0.1, "reg_lambda": 1.0,
}

DEFAULT_XGB = {
    "objective": "binary:logistic", "eval_metric": "auc",
    "tree_method": "hist", "enable_categorical": True,
    "n_estimators": 3000, "early_stopping_rounds": 100, "n_jobs": -1,
    "learning_rate": 0.03, "max_depth": 6,
    "subsample": 0.8, "colsample_bytree": 0.8,
    "reg_alpha": 0.1, "reg_lambda": 1.0, "gamma": 0.1,
}

DEFAULT_CAT = {
    "loss_function": "Logloss", "eval_metric": "AUC",
    "verbose": False, "early_stopping_rounds": 100,
    "bootstrap_type": "Bernoulli",
    "iterations": 3000, "learning_rate": 0.05, "depth": 6,
    "subsample": 0.8, "l2_leaf_reg": 3.0, "min_data_in_leaf": 20,
}


def main():
    parser = argparse.ArgumentParser(description="Heart Disease Prediction Pipeline")
    parser.add_argument("--skip-tuning", action="store_true", help="Skip Optuna tuning")
    parser.add_argument("--no-mlp", action="store_true", help="Skip MLP (faster)")
    parser.add_argument("--no-original", action="store_true", help="Don't merge UCI data")
    parser.add_argument("--submit", action="store_true", help="Auto-submit to Kaggle")
    parser.add_argument("--output", type=str, default=None, help="Output filename")
    args = parser.parse_args()

    t0 = time.time()
    print(f"Device: {DEVICE}")

    # Load & preprocess
    train, test, sub = load_data(use_original=not args.no_original)
    X_gbm, X_test_gbm, X_mlp, X_test_mlp, y, features = preprocess(train, test)
    print(f"Features: {len(features)} | Train: {len(X_gbm)} | Test: {len(X_test_gbm)}")

    # Hyperparameter tuning
    if args.skip_tuning:
        print("\nUsing default hyperparameters (skipping Optuna)")
        lgb_params, xgb_params, cat_params = DEFAULT_LGB, DEFAULT_XGB, DEFAULT_CAT
    else:
        lgb_params, xgb_params, cat_params = run_optuna(X_gbm, y)
        params_path = OUTPUT_DIR / "best_params.json"
        with open(params_path, "w") as f:
            json.dump({"lgb": lgb_params, "xgb": xgb_params, "cat": cat_params}, f, indent=2, default=str)
        print(f"Params saved -> {params_path}")

    # Train ensemble
    use_mlp = not args.no_mlp
    model_names = ["lgb", "xgb", "cat"] + (["mlp"] if use_mlp else [])
    total = len(RANDOM_SEEDS) * len(model_names) * N_FOLDS_FINAL
    print(f"\nFinal: {len(RANDOM_SEEDS)} seeds x {len(model_names)} models x {N_FOLDS_FINAL} folds = {total} trainings")

    result = train_all_models(
        X_gbm, X_test_gbm, X_mlp, X_test_mlp, y,
        lgb_params, xgb_params, cat_params,
        use_mlp=use_mlp,
    )

    # Weighted ensemble
    oofs = [result[f"oof_{name}"] for name in model_names]
    tests = [result[f"test_{name}"] for name in model_names]
    final_preds = optimize_weights(oofs, tests, y, [n.upper() for n in model_names])

    # Save submission
    output_name = args.output or "submission.csv"
    output_path = OUTPUT_DIR / output_name
    sub["Heart Disease"] = final_preds
    sub.to_csv(output_path, index=False)
    elapsed = (time.time() - t0) / 60
    print(f"\nSaved {output_path} (total: {elapsed:.1f} min)")

    # Auto-submit
    if args.submit:
        import subprocess
        print("Submitting to Kaggle...")
        res = subprocess.run(
            ["kaggle", "competitions", "submit",
             "-c", "playground-series-s6e2",
             "-f", str(output_path),
             "-m", f"Auto: {len(model_names)}models x {len(RANDOM_SEEDS)}seeds"],
            capture_output=True, text=True,
        )
        print(res.stdout)
        if res.stderr:
            print("STDERR:", res.stderr)


if __name__ == "__main__":
    main()
