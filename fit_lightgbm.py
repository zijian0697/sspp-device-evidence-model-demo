from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold


GLOBAL_PARAMETERS = {
    "objective": "regression",
    "n_estimators": 2200,
    "learning_rate": 0.02193391720861624,
    "num_leaves": 31,
    "max_depth": 5,
    "min_child_samples": 60,
    "min_child_weight": 4.195290120102963,
    "min_split_gain": 0.21465560635348307,
    "subsample": 0.6523733649761296,
    "subsample_freq": 1,
    "colsample_bytree": 0.43631077429790494,
    "feature_fraction_bynode": 0.8501040065831167,
    "reg_alpha": 0.003896318842466475,
    "reg_lambda": 0.14961102134464535,
    "path_smooth": 16.060511404148745,
    "max_bin": 255,
    "extra_trees": False,
    "force_col_wise": True,
    "verbosity": -1,
    "n_jobs": -1,
}

RESIDUAL_PARAMETERS = {
    "objective": "regression",
    "n_estimators": 1000,
    "learning_rate": 0.03640187089329351,
    "num_leaves": 15,
    "max_depth": 7,
    "min_child_samples": 81,
    "subsample": 0.8733945841896962,
    "subsample_freq": 1,
    "colsample_bytree": 0.553352167518011,
    "reg_alpha": 0.31631583585054984,
    "reg_lambda": 0.008682370274213593,
    "min_split_gain": 0.36452499028702556,
    "max_bin": 255,
    "force_col_wise": True,
    "verbosity": -1,
    "n_jobs": -1,
}

RESIDUAL_WEIGHT = 0.9572473668541284


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit the anonymous sparse device-evidence regression data."
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).parent / "data"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).parent / "outputs"
    )
    return parser.parse_args()


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(actual, predicted)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
    }


def main() -> None:
    args = parse_args()
    matrix = sparse.load_npz(args.data_dir / "X.npz").tocsr().astype(np.float32)
    residual_columns = np.load(args.data_dir / "residual_column_indices.npy")
    samples = pd.read_csv(args.data_dir / "samples.csv")
    required = ["sample_id", "target", "source_doi"]
    if list(samples.columns) != required:
        raise ValueError(f"Expected columns {required}, found {list(samples.columns)}")
    if matrix.shape[0] != len(samples):
        raise ValueError("The matrix and sample table are not aligned.")
    if samples.sample_id.duplicated().any():
        raise ValueError("sample_id must be unique.")
    if residual_columns.ndim != 1 or len(residual_columns) == 0:
        raise ValueError("The residual column index must be a non-empty vector.")
    if residual_columns.min() < 0 or residual_columns.max() >= matrix.shape[1]:
        raise ValueError("The residual column index is outside the matrix bounds.")
    if len(np.unique(residual_columns)) != len(residual_columns):
        raise ValueError("The residual column index contains duplicates.")

    target = samples.target.to_numpy(float)
    if not np.isfinite(target).all():
        raise ValueError("The target contains missing or non-finite values.")
    residual_matrix = matrix[:, residual_columns].tocsr()

    splitter = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    global_prediction = np.full(len(samples), np.nan, dtype=float)
    prediction = np.full(len(samples), np.nan, dtype=float)
    fold_assignment = np.zeros(len(samples), dtype=int)
    fold_metrics: list[dict[str, float | int]] = []

    for fold, (train, valid) in enumerate(splitter.split(matrix), start=1):
        global_model = lgb.LGBMRegressor(
            **GLOBAL_PARAMETERS, random_state=args.seed
        )
        global_model.fit(
            matrix[train],
            target[train],
            eval_set=[(matrix[valid], target[valid])],
            eval_metric="l1",
            callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)],
        )
        global_iteration = int(
            global_model.best_iteration_ or GLOBAL_PARAMETERS["n_estimators"]
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            train_base = global_model.predict(
                matrix[train], num_iteration=global_iteration
            )
            valid_base = global_model.predict(
                matrix[valid], num_iteration=global_iteration
            )

        residual_model = lgb.LGBMRegressor(
            **RESIDUAL_PARAMETERS, random_state=args.seed + 10000
        )
        residual_model.fit(
            residual_matrix[train],
            target[train] - train_base,
            eval_set=[(residual_matrix[valid], target[valid] - valid_base)],
            eval_metric="l2",
            callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(0)],
        )
        residual_iteration = int(
            residual_model.best_iteration_ or RESIDUAL_PARAMETERS["n_estimators"]
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            correction = residual_model.predict(
                residual_matrix[valid], num_iteration=residual_iteration
            )
        corrected = valid_base + RESIDUAL_WEIGHT * correction
        global_prediction[valid] = valid_base
        prediction[valid] = corrected
        fold_assignment[valid] = fold
        metrics = regression_metrics(target[valid], corrected)
        fold_metrics.append(
            {
                "fold": fold,
                "train_rows": int(len(train)),
                "valid_rows": int(len(valid)),
                "global_best_iteration": global_iteration,
                "residual_best_iteration": residual_iteration,
                **metrics,
            }
        )
        print(
            f"fold={fold}/{args.folds} r2={metrics['r2']:.6f} "
            f"global_iter={global_iteration} residual_iter={residual_iteration}",
            flush=True,
        )

    if not np.isfinite(prediction).all():
        raise RuntimeError("Out-of-fold prediction is incomplete.")
    summary = {
        "evaluation": "fully_random_row_level_five_fold",
        "folds": args.folds,
        "seed": args.seed,
        "rows": int(matrix.shape[0]),
        "columns": int(matrix.shape[1]),
        "residual_columns": int(len(residual_columns)),
        "residual_weight": RESIDUAL_WEIGHT,
        "metrics": regression_metrics(target, prediction),
        "fold_metrics": fold_metrics,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "sample_id": samples.sample_id,
            "fold": fold_assignment,
            "actual": target,
            "global_predicted": global_prediction,
            "predicted": prediction,
        }
    ).to_csv(args.output_dir / "oof_predictions.csv", index=False)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()
