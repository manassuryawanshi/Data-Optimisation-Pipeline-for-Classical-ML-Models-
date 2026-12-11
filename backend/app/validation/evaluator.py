import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.ingestion.loader import infer_column_type
from app.schemas.validation import (
    DatasetComparison,
    DownstreamEvaluationResult,
    ModelMetrics,
)


def compare_datasets(
    orig_df: pd.DataFrame,
    opt_df: pd.DataFrame,
    transformation_count: int,
) -> DatasetComparison:
    """Compare structural and quality metrics between original and optimised datasets."""
    orig_rows, orig_cols = int(len(orig_df)), int(len(orig_df.columns))
    opt_rows, opt_cols = int(len(opt_df)), int(len(opt_df.columns))

    orig_missing = int(orig_df.isna().sum().sum())
    opt_missing = int(opt_df.isna().sum().sum())
    miss_red = (
        round(((orig_missing - opt_missing) / orig_missing) * 100.0, 2)
        if orig_missing > 0
        else 0.0
    )

    orig_dups = int(orig_df.duplicated().sum())
    opt_dups = int(opt_df.duplicated().sum())
    dup_red = (
        round(((orig_dups - opt_dups) / orig_dups) * 100.0, 2)
        if orig_dups > 0
        else 0.0
    )

    orig_mem = int(orig_df.memory_usage(deep=True).sum())
    opt_mem = int(opt_df.memory_usage(deep=True).sum())
    mem_red = (
        round(((orig_mem - opt_mem) / orig_mem) * 100.0, 2)
        if orig_mem > 0
        else 0.0
    )

    orig_col_set = set(str(c) for c in orig_df.columns)
    opt_col_set = set(str(c) for c in opt_df.columns)
    removed = sorted(orig_col_set - opt_col_set)
    retained = [str(c) for c in opt_df.columns]

    dtype_changes = []
    for col in retained:
        if col in orig_df.columns and str(orig_df[col].dtype) != str(opt_df[col].dtype):
            dtype_changes.append(
                {
                    "column": col,
                    "original_dtype": str(orig_df[col].dtype),
                    "optimised_dtype": str(opt_df[col].dtype),
                }
            )

    return DatasetComparison(
        original_rows=orig_rows,
        optimised_rows=opt_rows,
        original_columns=orig_cols,
        optimised_columns=opt_cols,
        original_missing_cells=orig_missing,
        optimised_missing_cells=opt_missing,
        missing_reduction_pct=miss_red,
        original_duplicate_rows=orig_dups,
        optimised_duplicate_rows=opt_dups,
        duplicate_reduction_pct=dup_red,
        original_memory_bytes=orig_mem,
        optimised_memory_bytes=opt_mem,
        memory_reduction_pct=mem_red,
        removed_columns=removed,
        retained_columns=retained,
        dtype_changes=dtype_changes,
        transformation_count=transformation_count,
    )


def _build_pipeline(X: pd.DataFrame, task_type: str) -> Pipeline:
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]

    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=30)),
                    ]
                ),
                cat_cols,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    model = (
        RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=1)
        if task_type == "classification"
        else RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=1)
    )
    return Pipeline([("prep", preprocessor), ("model", model)])


def _evaluate_df(
    df: pd.DataFrame,
    target_column: str,
    task_type: str,
    excluded_cols: list[str] | None = None,
) -> tuple[ModelMetrics, int, int]:
    clean_df = df.dropna(subset=[target_column]).copy()
    drop_cols = [target_column] + [c for c in (excluded_cols or []) if c in clean_df.columns and c != target_column]
    X = clean_df.drop(columns=drop_cols)
    y = clean_df[target_column]

    if task_type == "classification":
        y = y.astype(str)
        vc = y.value_counts()
        stratify = y if (len(vc) >= 2 and vc.min() >= 2) else None
    else:
        y = pd.to_numeric(y, errors="coerce")
        valid_mask = y.notna()
        X = X.loc[valid_mask]
        y = y.loc[valid_mask]
        stratify = None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    pipe = _build_pipeline(X_train, task_type)
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    if task_type == "classification":
        avg = "binary" if y.nunique() == 2 else "weighted"
        classes = sorted(y.unique())
        pos_label = classes[1] if avg == "binary" else None
        kw = {"pos_label": pos_label} if pos_label is not None else {}

        roc_auc = None
        pr_auc = None
        if avg == "binary" and hasattr(pipe, "predict_proba"):
            try:
                proba = pipe.predict_proba(X_test)
                pos_idx = list(pipe.classes_).index(pos_label)
                y_bin = (y_test == pos_label).astype(int)
                if y_bin.nunique() == 2:
                    roc_auc = round(float(roc_auc_score(y_bin, proba[:, pos_idx])), 4)
                    pr_auc = round(float(average_precision_score(y_bin, proba[:, pos_idx])), 4)
            except Exception:
                pass

        return (
            ModelMetrics(
                accuracy=round(float(accuracy_score(y_test, preds)), 4),
                precision=round(float(precision_score(y_test, preds, average=avg, zero_division=0, **kw)), 4),
                recall=round(float(recall_score(y_test, preds, average=avg, zero_division=0, **kw)), 4),
                f1_score=round(float(f1_score(y_test, preds, average=avg, zero_division=0, **kw)), 4),
                roc_auc=roc_auc,
                pr_auc=pr_auc,
                confusion_matrix=confusion_matrix(y_test, preds, labels=classes).tolist(),
            ),
            len(X_train),
            len(X_test),
        )

    r2 = float(r2_score(y_test, preds))
    return (
        ModelMetrics(
            mae=round(float(mean_absolute_error(y_test, preds)), 4),
            mse=round(float(mean_squared_error(y_test, preds)), 4),
            rmse=round(float(root_mean_squared_error(y_test, preds)), 4),
            r2=round(0.0 if math.isnan(r2) else r2, 4),
        ),
        len(X_train),
        len(X_test),
    )


def evaluate_downstream(
    orig_df: pd.DataFrame,
    opt_df: pd.DataFrame,
    target_column: str | None,
    excluded_modelling_columns: list[str] | None = None,
) -> DownstreamEvaluationResult:
    """Run leak-free baseline vs optimised evaluation when target_column is set."""
    if not target_column or target_column not in orig_df.columns or target_column not in opt_df.columns:
        return DownstreamEvaluationResult(
            available=False,
            note="No target column selected (or target not present in both versions); downstream ML evaluation skipped.",
        )

    if len(orig_df) < 20 or len(opt_df) < 20:
        return DownstreamEvaluationResult(
            available=False,
            note="At least 20 rows are required for reproducible train/test split evaluation.",
        )

    if len(orig_df.columns) < 2 or len(opt_df.columns) < 2:
        return DownstreamEvaluationResult(
            available=False,
            note="At least 1 feature column alongside target is required.",
        )

    inferred = infer_column_type(orig_df[target_column])
    n_unique = int(orig_df[target_column].dropna().nunique())
    if inferred in ("boolean", "categorical") or (inferred == "numerical" and n_unique <= 10):
        task_type = "classification"
        model_name = "RandomForestClassifier"
    else:
        task_type = "regression"
        model_name = "RandomForestRegressor"

    class_dist = None
    imbalance_note = ""
    if task_type == "classification":
        vc = orig_df[target_column].dropna().astype(str).value_counts()
        class_dist = {str(k): int(v) for k, v in vc.items()}
        if len(vc) >= 2 and (vc.min() / vc.sum()) < 0.30:
            imbalance_note = (
                f" Class imbalance detected (minority class {round((vc.min() / vc.sum()) * 100, 1)}%); "
                "prioritize F1, ROC-AUC, and PR-AUC over raw accuracy."
            )

    try:
        orig_metrics, train_n, test_n = _evaluate_df(orig_df, target_column, task_type)
        opt_metrics, _, _ = _evaluate_df(
            opt_df, target_column, task_type, excluded_cols=excluded_modelling_columns
        )
        return DownstreamEvaluationResult(
            available=True,
            task_type=task_type,
            model_name=model_name,
            train_rows=train_n,
            test_rows=test_n,
            class_distribution=class_dist,
            excluded_modelling_columns=excluded_modelling_columns or [],
            original_metrics=orig_metrics,
            optimised_metrics=opt_metrics,
            note=(
                "Evaluated with identical 80/20 split (random_state=42) and leak-free preprocessing fitted on training data only."
                + imbalance_note
                + " Optimisation does not guarantee higher predictive performance on every dataset."
            ),
        )
    except Exception as exc:
        return DownstreamEvaluationResult(
            available=False,
            note=f"Downstream evaluation could not complete: {exc}",
        )
