import uuid
from typing import Any

import numpy as np
import pandas as pd

from app.schemas.analysis import ColumnProfile, DataQualityResponse, DatasetProfileResponse, QualityFinding


def _finding(
    column_name: str,
    issue_type: str,
    severity: str,
    description: str,
    supporting_statistics: dict[str, Any],
    recommended_action: str,
    confidence: float,
) -> QualityFinding:
    return QualityFinding(
        id=str(uuid.uuid4()),
        column_name=column_name,
        issue_type=issue_type,
        severity=severity,
        description=description,
        supporting_statistics=supporting_statistics,
        recommended_action=recommended_action,
        confidence=round(confidence, 2),
    )


def analyze_data_quality(
    dataset_id: str,
    df: pd.DataFrame,
    profile: DatasetProfileResponse,
) -> DataQualityResponse:
    """Run statistical data-quality checks across rows, columns, and values."""
    findings: list[QualityFinding] = []
    col_profiles: dict[str, ColumnProfile] = {c.name: c for c in profile.columns}

    # 1. Duplicate rows
    if profile.duplicate_row_count > 0:
        sev = "high" if profile.duplicate_row_pct >= 5.0 else "medium"
        findings.append(
            _finding(
                column_name="__dataset__",
                issue_type="duplicate_rows",
                severity=sev,
                description=f"Dataset contains {profile.duplicate_row_count} exact duplicate rows ({profile.duplicate_row_pct}%).",
                supporting_statistics={
                    "duplicate_row_count": profile.duplicate_row_count,
                    "duplicate_row_pct": profile.duplicate_row_pct,
                    "total_rows": profile.row_count,
                },
                recommended_action="Review and remove exact duplicate rows if each row should represent a unique observation.",
                confidence=0.98,
            )
        )

    # 2. Exact & near-duplicate columns
    cols = list(df.columns)
    seen_exact_pairs: set[tuple[str, str]] = set()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c1, c2 = str(cols[i]), str(cols[j])
            s1, s2 = df[cols[i]], df[cols[j]]
            if s1.equals(s2):
                seen_exact_pairs.add((c1, c2))
                findings.append(
                    _finding(
                        column_name=f"{c1} & {c2}",
                        issue_type="duplicate_column",
                        severity="high",
                        description=f"Columns '{c1}' and '{c2}' contain identical values across all rows.",
                        supporting_statistics={"columns": [c1, c2], "match_ratio": 1.0},
                        recommended_action=f"Consider removing one of the exact duplicate columns ('{c2}') after verifying semantic intent.",
                        confidence=0.99,
                    )
                )
            elif len(df) >= 10:
                both_valid = s1.notna() & s2.notna()
                if both_valid.sum() >= 10:
                    match_ratio = float((s1[both_valid].astype(str) == s2[both_valid].astype(str)).mean())
                    if match_ratio >= 0.98:
                        findings.append(
                            _finding(
                                column_name=f"{c1} & {c2}",
                                issue_type="near_duplicate_column",
                                severity="medium",
                                description=f"Columns '{c1}' and '{c2}' match on {round(match_ratio * 100, 2)}% of non-null rows.",
                                supporting_statistics={
                                    "columns": [c1, c2],
                                    "match_ratio": round(match_ratio, 4),
                                    "compared_rows": int(both_valid.sum()),
                                },
                                recommended_action=f"Inspect '{c1}' and '{c2}' for near-duplicate redundancy.",
                                confidence=0.88,
                            )
                        )

    # 3. Missingness patterns (co-missingness across columns)
    missing_cols = [c.name for c in profile.columns if c.missing_count > 0]
    if len(missing_cols) >= 2:
        miss_matrix = df[missing_cols].isna().astype(int)
        corr = miss_matrix.corr()
        for i in range(len(missing_cols)):
            for j in range(i + 1, len(missing_cols)):
                c1, c2 = missing_cols[i], missing_cols[j]
                r = corr.loc[c1, c2]
                if pd.notna(r) and abs(float(r)) >= 0.7:
                    findings.append(
                        _finding(
                            column_name=f"{c1} & {c2}",
                            issue_type="missingness_pattern",
                            severity="low",
                            description=f"Missing values in '{c1}' and '{c2}' co-occur strongly (correlation {round(float(r), 3)}).",
                            supporting_statistics={"co_missing_corr": round(float(r), 4), "columns": [c1, c2]},
                            recommended_action="Investigate structural missingness (MAR/MNAR) before imputing independently.",
                            confidence=0.82,
                        )
                    )

    # 4. Per-column checks
    for col in df.columns:
        col_name = str(col)
        series = df[col]
        cp = col_profiles[col_name]

        # Missing values
        if cp.missing_count > 0:
            if cp.missing_pct >= 50.0:
                sev = "high"
                action = f"Consider dropping '{col_name}' or adding a missingness indicator; {cp.missing_pct}% of values are missing."
            elif cp.missing_pct >= 10.0:
                sev = "medium"
                if cp.inferred_type == "numerical":
                    method = "median" if (cp.skewness is not None and abs(cp.skewness) >= 1.0) else "mean"
                    action = f"Impute missing values using {method} (or model-based imputation) and verify distribution impact."
                else:
                    action = "Impute missing values using mode or an explicit 'Unknown' category."
            else:
                sev = "low"
                if cp.inferred_type == "numerical":
                    method = "median" if (cp.skewness is not None and abs(cp.skewness) >= 1.0) else "mean"
                    action = f"Impute {cp.missing_count} missing values using {method}."
                else:
                    action = f"Impute {cp.missing_count} missing values using mode."

            findings.append(
                _finding(
                    column_name=col_name,
                    issue_type="missing_values",
                    severity=sev,
                    description=f"Column '{col_name}' has {cp.missing_count} missing values ({cp.missing_pct}%).",
                    supporting_statistics={
                        "missing_count": cp.missing_count,
                        "missing_pct": cp.missing_pct,
                        "inferred_type": cp.inferred_type,
                    },
                    recommended_action=action,
                    confidence=0.99,
                )
            )

        # Constant & near-constant & low-variance
        if cp.is_constant:
            findings.append(
                _finding(
                    column_name=col_name,
                    issue_type="constant_feature",
                    severity="high",
                    description=f"Column '{col_name}' has only {cp.unique_count} unique non-null value and carries zero variance.",
                    supporting_statistics={"unique_count": cp.unique_count, "non_null_count": cp.non_null_count},
                    recommended_action=f"Remove constant column '{col_name}' unless required as metadata.",
                    confidence=0.99,
                )
            )
        elif cp.is_near_constant:
            top_pct = cp.top_values[0]["pct"] if cp.top_values else 95.0
            findings.append(
                _finding(
                    column_name=col_name,
                    issue_type="near_constant_feature",
                    severity="medium",
                    description=f"Column '{col_name}' is dominated by a single value ({top_pct}% of rows).",
                    supporting_statistics={"dominant_pct": top_pct, "unique_count": cp.unique_count},
                    recommended_action="Review whether rare categories carry signal; consider removal or rare-label grouping.",
                    confidence=0.9,
                )
            )
        elif cp.inferred_type == "numerical" and cp.std is not None and cp.mean is not None:
            if cp.std == 0.0:
                findings.append(
                    _finding(
                        column_name=col_name,
                        issue_type="zero_variance",
                        severity="high",
                        description=f"Numerical column '{col_name}' has zero standard deviation.",
                        supporting_statistics={"std": 0.0, "mean": cp.mean},
                        recommended_action=f"Remove zero-variance column '{col_name}'.",
                        confidence=0.99,
                    )
                )
            elif abs(cp.mean) > 1e-9 and (cp.std / abs(cp.mean)) < 1e-4:
                findings.append(
                    _finding(
                        column_name=col_name,
                        issue_type="low_variance",
                        severity="low",
                        description=f"Numerical column '{col_name}' has extremely low coefficient of variation.",
                        supporting_statistics={"std": cp.std, "mean": cp.mean},
                        recommended_action="Verify whether small variations are meaningful before scaling or dropping.",
                        confidence=0.8,
                    )
                )

        # Identifier detection (never auto-remove)
        if cp.is_potential_identifier:
            findings.append(
                _finding(
                    column_name=col_name,
                    issue_type="potential_identifier",
                    severity="medium",
                    description=f"Column '{col_name}' has high uniqueness ({round(cp.cardinality_ratio * 100, 1)}%) and appears to be an identifier.",
                    supporting_statistics={
                        "unique_count": cp.unique_count,
                        "cardinality_ratio": cp.cardinality_ratio,
                    },
                    recommended_action="Exclude from predictive modelling features if it is an arbitrary ID, or retain if needed for record traceability.",
                    confidence=0.85,
                )
            )

        # Invalid values & outliers
        if cp.inferred_type == "numerical":
            num_s = pd.to_numeric(series, errors="coerce")
            inf_count = int(np.isinf(num_s.dropna()).sum())
            if inf_count > 0:
                findings.append(
                    _finding(
                        column_name=col_name,
                        issue_type="infinite_values",
                        severity="high",
                        description=f"Column '{col_name}' contains {inf_count} infinite (+/-inf) values.",
                        supporting_statistics={"infinite_count": inf_count},
                        recommended_action="Replace infinite values with NaN and impute or cap.",
                        confidence=0.99,
                    )
                )

            clean = num_s.replace([np.inf, -np.inf], np.nan).dropna()
            if len(clean) >= 10 and cp.iqr is not None and cp.iqr > 0 and cp.q25 is not None and cp.q75 is not None:
                lower = cp.q25 - 1.5 * cp.iqr
                upper = cp.q75 + 1.5 * cp.iqr
                iqr_outliers = int(((clean < lower) | (clean > upper)).sum())
                iqr_pct = round((iqr_outliers / len(clean)) * 100.0, 2)

                z_outliers = 0
                if cp.std and cp.std > 0 and cp.mean is not None:
                    z_scores = (clean - cp.mean).abs() / cp.std
                    z_outliers = int((z_scores > 3.0).sum())

                if iqr_outliers > 0 or z_outliers > 0:
                    skew_note = ""
                    if cp.skewness is not None and abs(cp.skewness) >= 1.5:
                        skew_note = f" Note: distribution is skewed (skewness={cp.skewness}); extreme values may reflect natural skew rather than errors."
                    sev = "medium" if iqr_pct >= 5.0 or z_outliers > 0 else "low"
                    findings.append(
                        _finding(
                            column_name=col_name,
                            issue_type="outliers",
                            severity=sev,
                            description=f"Detected {iqr_outliers} IQR outliers ({iqr_pct}%) and {z_outliers} Z-score (|z|>3) outliers in '{col_name}'.{skew_note}",
                            supporting_statistics={
                                "iqr_outlier_count": iqr_outliers,
                                "iqr_outlier_pct": iqr_pct,
                                "z_score_outlier_count": z_outliers,
                                "iqr_bounds": [round(lower, 4), round(upper, 4)],
                                "skewness": cp.skewness,
                            },
                            recommended_action="Inspect extreme values; apply winsorisation, log-transform, or robust scaling if appropriate.",
                            confidence=0.82 if not skew_note else 0.65,
                        )
                    )

        elif cp.inferred_type == "datetime":
            non_null = series.dropna().astype(str).str.strip()
            parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
            invalid_dates = int(parsed.isna().sum())
            if invalid_dates > 0:
                findings.append(
                    _finding(
                        column_name=col_name,
                        issue_type="invalid_dates",
                        severity="medium",
                        description=f"Datetime column '{col_name}' has {invalid_dates} values that fail date parsing.",
                        supporting_statistics={"invalid_date_count": invalid_dates, "total_non_null": len(non_null)},
                        recommended_action="Standardize date formats or coerce unparseable entries to NaT.",
                        confidence=0.92,
                    )
                )

        elif cp.inferred_type == "categorical":
            non_null = series.dropna().astype(str)
            if len(non_null) > 0:
                # Check whitespace or casing inconsistencies
                raw_unique = non_null.nunique()
                norm_unique = non_null.str.strip().str.lower().nunique()
                if norm_unique < raw_unique:
                    findings.append(
                        _finding(
                            column_name=col_name,
                            issue_type="inconsistent_categories",
                            severity="low",
                            description=f"Categorical column '{col_name}' has {raw_unique - norm_unique} casing/whitespace variants.",
                            supporting_statistics={
                                "raw_unique_count": int(raw_unique),
                                "normalized_unique_count": int(norm_unique),
                            },
                            recommended_action="Normalize string casing and trim leading/trailing whitespace.",
                            confidence=0.94,
                        )
                    )
                # Check mixed numeric vs text values in categorical/object column
                numeric_parsable = pd.to_numeric(non_null, errors="coerce").notna()
                num_ratio = float(numeric_parsable.mean())
                if 0.05 < num_ratio < 0.95:
                    findings.append(
                        _finding(
                            column_name=col_name,
                            issue_type="mixed_data_types",
                            severity="medium",
                            description=f"Column '{col_name}' mixes numeric ({round(num_ratio * 100, 1)}%) and non-numeric values.",
                            supporting_statistics={
                                "numeric_ratio": round(num_ratio, 4),
                                "non_null_count": int(len(non_null)),
                            },
                            recommended_action="Inspect non-numeric entries for placeholder strings (e.g., 'N/A', '?') and standardize dtype.",
                            confidence=0.87,
                        )
                    )

    high_cnt = sum(1 for f in findings if f.severity == "high")
    med_cnt = sum(1 for f in findings if f.severity == "medium")
    low_cnt = sum(1 for f in findings if f.severity == "low")

    return DataQualityResponse(
        dataset_id=dataset_id,
        total_findings=len(findings),
        high_severity_count=high_cnt,
        medium_severity_count=med_cnt,
        low_severity_count=low_cnt,
        findings=findings,
    )
