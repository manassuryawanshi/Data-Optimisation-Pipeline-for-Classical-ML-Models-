from typing import Any

import numpy as np
import pandas as pd


def apply_approved_transformations(
    df: pd.DataFrame,
    approved_recs: list[dict[str, Any]],
    target_column: str | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[str]]:
    """
    Apply ONLY approved/modified transformations to a copy of the DataFrame.
    Never mutates the original DataFrame or removes the target column.
    Returns (transformed_df, applied_log_entries, excluded_modelling_columns).
    """
    out_df = df.copy()
    applied: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    excluded_modelling: list[str] = []

    # Identify columns scheduled for removal so we eliminate redundant preprocessing on them
    columns_to_drop = {
        rec["action_payload"].get("column")
        for rec in approved_recs
        if rec["action_payload"].get("action") == "drop_column"
        and rec["action_payload"].get("column")
        and rec["action_payload"].get("column") != target_column
    }

    def _priority(rec: dict[str, Any]) -> int:
        act = rec["action_payload"].get("action", "")
        if act == "drop_duplicate_rows":
            return 1
        if act in ("impute_median", "impute_mean", "impute_mode", "winsorize_iqr", "scale_standard"):
            return 2
        if act in ("exclude_from_modelling", "drop_column"):
            return 3
        return 4

    ordered = sorted(approved_recs, key=_priority)

    for rec in ordered:
        payload = rec["action_payload"]
        action = payload.get("action")
        col = payload.get("column")
        rec_id = rec.get("id")
        approval_status = rec.get("status", "approved")

        # Skip redundant transformations on columns scheduled to be dropped
        if (
            action in ("impute_median", "impute_mean", "impute_mode", "winsorize_iqr", "scale_standard", "exclude_from_modelling")
            and col in columns_to_drop
        ):
            skipped.append(
                {
                    "rec_id": rec_id,
                    "transformation_type": action,
                    "column": col,
                    "reason": f"Skipped because column '{col}' is scheduled for removal in the same pipeline.",
                }
            )
            continue

        if action == "drop_duplicate_rows":
            before = len(out_df)
            out_df = out_df.drop_duplicates().reset_index(drop=True)
            removed = before - len(out_df)
            applied.append(
                {
                    "rec_id": rec_id,
                    "transformation_type": "drop_duplicate_rows",
                    "affected_columns": ["__dataset__"],
                    "parameters": {"rows_removed": int(removed)},
                    "affected_rows": int(removed),
                    "approval_status": approval_status,
                }
            )

        elif action == "exclude_from_modelling" and col and col in out_df.columns:
            if col == target_column:
                continue
            if col not in excluded_modelling:
                excluded_modelling.append(col)
            applied.append(
                {
                    "rec_id": rec_id,
                    "transformation_type": "exclude_from_modelling",
                    "affected_columns": [col],
                    "parameters": {"column": col, "preserved_in_export": True},
                    "affected_rows": 0,
                    "approval_status": approval_status,
                }
            )

        elif action == "drop_column" and col and col in out_df.columns:
            if col == target_column:
                continue
            out_df = out_df.drop(columns=[col])
            applied.append(
                {
                    "rec_id": rec_id,
                    "transformation_type": "drop_column",
                    "affected_columns": [col],
                    "parameters": {"column": col},
                    "affected_rows": int(len(out_df)),
                    "approval_status": approval_status,
                }
            )

        elif action == "impute_median" and col and col in out_df.columns:
            num_s = pd.to_numeric(out_df[col], errors="coerce")
            med = num_s.median()
            if pd.notna(med):
                missing_before = int(out_df[col].isna().sum())
                out_df[col] = num_s.fillna(float(med))
                applied.append(
                    {
                        "rec_id": rec_id,
                        "transformation_type": "impute_median",
                        "affected_columns": [col],
                        "parameters": {"fill_value": round(float(med), 6), "imputed_count": missing_before},
                        "affected_rows": missing_before,
                        "approval_status": approval_status,
                    }
                )

        elif action == "impute_mean" and col and col in out_df.columns:
            num_s = pd.to_numeric(out_df[col], errors="coerce")
            mean_val = num_s.mean()
            if pd.notna(mean_val):
                missing_before = int(out_df[col].isna().sum())
                out_df[col] = num_s.fillna(float(mean_val))
                applied.append(
                    {
                        "rec_id": rec_id,
                        "transformation_type": "impute_mean",
                        "affected_columns": [col],
                        "parameters": {"fill_value": round(float(mean_val), 6), "imputed_count": missing_before},
                        "affected_rows": missing_before,
                        "approval_status": approval_status,
                    }
                )

        elif action == "impute_mode" and col and col in out_df.columns:
            mode_vals = out_df[col].dropna().mode()
            if len(mode_vals) > 0:
                fill_val = mode_vals.iloc[0]
                missing_before = int(out_df[col].isna().sum())
                out_df[col] = out_df[col].fillna(fill_val)
                applied.append(
                    {
                        "rec_id": rec_id,
                        "transformation_type": "impute_mode",
                        "affected_columns": [col],
                        "parameters": {"fill_value": str(fill_val), "imputed_count": missing_before},
                        "affected_rows": missing_before,
                        "approval_status": approval_status,
                    }
                )

        elif action == "winsorize_iqr" and col and col in out_df.columns:
            num_s = pd.to_numeric(out_df[col], errors="coerce")
            clean = num_s.dropna()
            if len(clean) >= 4:
                q1 = float(clean.quantile(0.25))
                q3 = float(clean.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr
                    capped_count = int(((num_s < lower) | (num_s > upper)).sum())
                    out_df[col] = num_s.clip(lower=lower, upper=upper)
                    applied.append(
                        {
                            "rec_id": rec_id,
                            "transformation_type": "winsorize_iqr",
                            "affected_columns": [col],
                            "parameters": {"lower_bound": round(lower, 4), "upper_bound": round(upper, 4)},
                            "affected_rows": capped_count,
                            "approval_status": approval_status,
                        }
                    )

        elif action == "scale_standard" and col and col in out_df.columns:
            num_s = pd.to_numeric(out_df[col], errors="coerce")
            std = float(num_s.std())
            if std > 0 and not np.isnan(std):
                mean_v = float(num_s.mean())
                out_df[col] = (num_s - mean_v) / std
                applied.append(
                    {
                        "rec_id": rec_id,
                        "transformation_type": "scale_standard",
                        "affected_columns": [col],
                        "parameters": {"mean": round(mean_v, 4), "std": round(std, 4)},
                        "affected_rows": int(num_s.notna().sum()),
                        "approval_status": approval_status,
                    }
                )

    return out_df, applied, excluded_modelling, skipped
