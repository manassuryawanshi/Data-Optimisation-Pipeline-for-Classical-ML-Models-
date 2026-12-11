import math
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from app.schemas.analysis import DatasetProfileResponse, RelationshipAnalysisResponse
from app.schemas.semantic import SemanticRelationshipHypothesis, VerifiedHypothesis
from app.statistical_analysis.correlations import check_distribution_similarity


def _verify_age_dob(
    df: pd.DataFrame,
    num_col: str,
    dt_col: str,
    hyp: SemanticRelationshipHypothesis,
    reference_date: date | None = None,
) -> VerifiedHypothesis:
    """
    Verify consistency between a datetime column (e.g. date_of_birth) and numerical age column
    using an explicit reference date and completed-year calculation.
    """
    ref = pd.Timestamp(reference_date or date.today())
    dob = pd.to_datetime(df[dt_col], errors="coerce")
    age = pd.to_numeric(df[num_col], errors="coerce")
    valid = dob.notna() & age.notna()

    if int(valid.sum()) < 5:
        return VerifiedHypothesis(
            hypothesis=hyp,
            verification_status="inconclusive",
            distinction_category="temporal_derived",
            verification_metrics={
                "reference_date": ref.strftime("%Y-%m-%d"),
                "valid_records": int(valid.sum()),
                "total_records": int(len(df)),
            },
            verification_summary="Insufficient valid paired date and age records to verify temporal derivation.",
        )

    dob_v = dob[valid]
    age_v = age[valid]
    # Exact completed years as of reference date
    had_birthday = (dob_v.dt.month < ref.month) | (
        (dob_v.dt.month == ref.month) & (dob_v.dt.day <= ref.day)
    )
    completed_age = (ref.year - dob_v.dt.year) - (~had_birthday).astype(int)

    diff = (completed_age - age_v).abs()
    exact_match = float((diff == 0).mean())
    within_1_yr = float((diff <= 1).mean())

    metrics = {
        "reference_date": ref.strftime("%Y-%m-%d"),
        "valid_records": int(valid.sum()),
        "missing_or_invalid_records": int((~valid).sum()),
        "exact_match_ratio": round(exact_match, 4),
        "within_1_year_ratio": round(within_1_yr, 4),
        "mean_abs_diff_years": round(float(diff.mean()), 3),
    }

    if exact_match >= 0.95:
        status = "verified"
        summary = (
            f"Verified against reference date {metrics['reference_date']}: "
            f"{round(exact_match * 100, 1)}% of {metrics['valid_records']} valid records match completed age exactly."
        )
    elif within_1_yr >= 0.90:
        status = "partially_supported"
        summary = (
            f"Partially supported against reference date {metrics['reference_date']}: "
            f"{round(exact_match * 100, 1)}% match exactly, while {round(within_1_yr * 100, 1)}% match within ±1 year "
            "(likely due to dataset snapshot date offset or birthday-month boundary)."
        )
    elif within_1_yr >= 0.50:
        status = "inconclusive"
        summary = (
            f"Inconclusive against {metrics['reference_date']}: {round(within_1_yr * 100, 1)}% within ±1 year; "
            f"mean discrepancy is {metrics['mean_abs_diff_years']} years."
        )
    else:
        status = "not_supported"
        summary = (
            f"Not supported against {metrics['reference_date']}: only {round(within_1_yr * 100, 1)}% match within ±1 year."
        )

    return VerifiedHypothesis(
        hypothesis=hyp,
        verification_status=status,
        distinction_category="temporal_derived",
        verification_metrics=metrics,
        verification_summary=summary,
    )


def _check_composite_formula(
    df: pd.DataFrame,
    src: str,
    dst: str,
    numerical_cols: list[str],
) -> dict[str, Any] | None:
    """Check if dst ≈ src * other or src * dst ≈ other across numerical columns."""
    candidates = [c for c in numerical_cols if c not in (src, dst)]
    if not candidates:
        return None

    s_src = pd.to_numeric(df[src], errors="coerce")
    s_dst = pd.to_numeric(df[dst], errors="coerce")

    for third in candidates:
        s_third = pd.to_numeric(df[third], errors="coerce")
        valid = s_src.notna() & s_dst.notna() & s_third.notna()
        if int(valid.sum()) < 5:
            continue
        a, b, c = s_src[valid], s_dst[valid], s_third[valid]

        # Test a * c == b (e.g. quantity * unit_price == total_amount)
        if b.abs().mean() > 1e-9:
            err_prod = float(((a * c) - b).abs().mean() / b.abs().mean())
            if err_prod < 0.01:
                return {"formula": f"{dst} ≈ {src} * {third}", "relative_mae": round(err_prod, 6)}
            err_sum = float(((a + c) - b).abs().mean() / b.abs().mean())
            if err_sum < 0.01:
                return {"formula": f"{dst} ≈ {src} + {third}", "relative_mae": round(err_sum, 6)}

        # Test b * c == a
        if a.abs().mean() > 1e-9:
            err_prod2 = float(((b * c) - a).abs().mean() / a.abs().mean())
            if err_prod2 < 0.01:
                return {"formula": f"{src} ≈ {dst} * {third}", "relative_mae": round(err_prod2, 6)}

    return None


def verify_semantic_hypotheses(
    df: pd.DataFrame,
    profile: DatasetProfileResponse,
    relationships: RelationshipAnalysisResponse,
    hypotheses: list[SemanticRelationshipHypothesis],
    reference_date: date | None = None,
) -> list[VerifiedHypothesis]:
    """
    Independently verify LLM-proposed semantic hypotheses using Python statistical checks.
    Clearly distinguishes semantic similarity, statistical correlation, mathematical dependency,
    composite formulas, temporal derivations, and genuine redundancy.
    """
    type_map = {c.name: c.inferred_type for c in profile.columns}
    numerical_cols = [c.name for c in profile.columns if c.inferred_type == "numerical" and not c.is_constant]
    verified: list[VerifiedHypothesis] = []

    for hyp in hypotheses:
        src = hyp.source_feature
        dst = hyp.related_feature

        if src not in df.columns or dst not in df.columns or src == dst:
            verified.append(
                VerifiedHypothesis(
                    hypothesis=hyp,
                    verification_status="unverifiable",
                    distinction_category="unverified",
                    verification_metrics={},
                    verification_summary=f"One or both columns ('{src}', '{dst}') were not found as distinct columns.",
                )
            )
            continue

        src_type = type_map.get(src, "text")
        dst_type = type_map.get(dst, "text")

        # 1. Exact equality
        if df[src].equals(df[dst]):
            verified.append(
                VerifiedHypothesis(
                    hypothesis=hyp,
                    verification_status="verified",
                    distinction_category="genuinely_redundant",
                    verification_metrics={"exact_match": True},
                    verification_summary=f"Verified: '{src}' and '{dst}' are exact duplicates across all rows.",
                )
            )
            continue

        # 2. Temporal derivation (datetime <-> numerical, e.g. date_of_birth <-> age)
        if {src_type, dst_type} == {"datetime", "numerical"}:
            dt_col = src if src_type == "datetime" else dst
            num_col = dst if src_type == "datetime" else src
            verified.append(_verify_age_dob(df, num_col, dt_col, hyp, reference_date=reference_date))
            continue

        # 3. Numerical mathematical, composite, and statistical verification
        if src_type == "numerical" and dst_type == "numerical":
            pair_df = pd.DataFrame(
                {
                    "x": pd.to_numeric(df[src], errors="coerce"),
                    "y": pd.to_numeric(df[dst], errors="coerce"),
                }
            ).dropna()

            if len(pair_df) < 5:
                verified.append(
                    VerifiedHypothesis(
                        hypothesis=hyp,
                        verification_status="inconclusive",
                        distinction_category="unverified",
                        verification_metrics={"valid_rows": len(pair_df)},
                        verification_summary="Insufficient paired non-null numerical rows for statistical verification.",
                    )
                )
                continue

            # Check composite formula first (e.g. quantity * unit_price = total_amount)
            comp = _check_composite_formula(df, src, dst, numerical_cols)
            if comp:
                verified.append(
                    VerifiedHypothesis(
                        hypothesis=hyp,
                        verification_status="verified",
                        distinction_category="composite_formula",
                        verification_metrics=comp,
                        verification_summary=f"Verified composite relationship: {comp['formula']} (relative MAE={comp['relative_mae']}).",
                    )
                )
                continue

            pearson = relationships.pearson_matrix.get(src, {}).get(dst)
            spearman = relationships.spearman_matrix.get(src, {}).get(dst)
            ks_p = check_distribution_similarity(df[src], df[dst])

            X = pair_df[["x"]].to_numpy(dtype=float)
            y = pair_df["y"].to_numpy(dtype=float)
            reg = LinearRegression().fit(X, y)
            r2 = float(reg.score(X, y))
            if math.isnan(r2):
                r2 = 0.0

            ratio_cv = None
            non_zero = pair_df[pair_df["x"].abs() > 1e-9]
            if len(non_zero) >= 5:
                ratios = non_zero["y"] / non_zero["x"]
                mean_ratio = float(ratios.mean())
                if abs(mean_ratio) > 1e-9:
                    ratio_cv = round(float(ratios.std() / abs(mean_ratio)), 5)

            metrics: dict[str, Any] = {
                "linear_r2": round(r2, 4),
                "slope": round(float(reg.coef_[0]), 4),
                "intercept": round(float(reg.intercept_), 4),
                "pearson": pearson,
                "spearman": spearman,
                "ks_p_value": ks_p,
                "ratio_cv": ratio_cv,
            }

            if r2 >= 0.995 or (ratio_cv is not None and ratio_cv < 0.01):
                status = "verified"
                distinction = "mathematically_dependent"
                summary = (
                    f"Verified mathematical dependency: linear R²={metrics['linear_r2']}"
                    + (f", constant ratio CV={ratio_cv}" if ratio_cv is not None else "")
                    + "."
                )
            elif r2 >= 0.85 or max(abs(pearson or 0.0), abs(spearman or 0.0)) >= 0.80:
                status = "verified"
                distinction = "statistically_correlated"
                summary = (
                    f"Strong statistical association observed (Pearson={pearson}, Spearman={spearman}, R²={metrics['linear_r2']})."
                )
            elif max(abs(pearson or 0.0), abs(spearman or 0.0)) >= 0.40:
                status = "partially_supported"
                distinction = "statistically_correlated"
                summary = (
                    f"Moderate statistical association (Pearson={pearson}, Spearman={spearman}); not strictly redundant."
                )
            else:
                status = "not_supported"
                distinction = "semantically_similar_only"
                summary = (
                    f"Weak statistical evidence (Pearson={pearson}, Spearman={spearman}, R²={metrics['linear_r2']}); "
                    "relationship appears conceptual rather than statistically redundant."
                )

            verified.append(
                VerifiedHypothesis(
                    hypothesis=hyp,
                    verification_status=status,
                    distinction_category=distinction,
                    verification_metrics=metrics,
                    verification_summary=summary,
                )
            )
            continue

        # 4. Categorical / mixed association check via Mutual Information
        mi_val = None
        for p in relationships.mutual_info_pairs:
            if {p.source, p.target} == {src, dst}:
                mi_val = p.mutual_information
                break

        if mi_val is not None and mi_val >= 0.35:
            verified.append(
                VerifiedHypothesis(
                    hypothesis=hyp,
                    verification_status="verified",
                    distinction_category="statistically_correlated",
                    verification_metrics={"mutual_information": mi_val},
                    verification_summary=f"Verified non-linear/categorical dependency (Mutual Information={mi_val}).",
                )
            )
        else:
            verified.append(
                VerifiedHypothesis(
                    hypothesis=hyp,
                    verification_status="inconclusive" if mi_val is None else "partially_supported",
                    distinction_category="semantically_similar_only",
                    verification_metrics={"mutual_information": mi_val},
                    verification_summary="Conceptual relationship proposed by LLM; limited numerical/MI evidence.",
                )
            )

    return verified
