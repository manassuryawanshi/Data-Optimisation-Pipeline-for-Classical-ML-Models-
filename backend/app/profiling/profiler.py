import math
from typing import Any

import numpy as np
import pandas as pd

from app.config import settings
from app.ingestion.loader import infer_column_type
from app.schemas.analysis import ColumnProfile, DatasetProfileResponse


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, 6)
    except (TypeError, ValueError):
        return None


def _distribution_hint(series: pd.Series, inferred_type: str) -> str | None:
    if inferred_type != "numerical":
        return None
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 5:
        return "insufficient_data"
    if clean.nunique() <= 1:
        return "constant"
    zero_ratio = float((clean == 0).mean())
    skew = _safe_float(clean.skew())
    kurt = _safe_float(clean.kurt())
    if zero_ratio >= 0.5:
        return "zero_inflated"
    if skew is not None:
        if abs(skew) >= 1.5:
            return "right_skewed" if skew > 0 else "left_skewed"
        if abs(skew) >= 0.5:
            return "moderately_right_skewed" if skew > 0 else "moderately_left_skewed"
    if kurt is not None and kurt < -1.0:
        return "platykurtic_or_uniform_like"
    if kurt is not None and kurt > 2.0:
        return "heavy_tailed"
    return "approximately_symmetric"


def _is_potential_identifier(
    col_name: str,
    series: pd.Series,
    inferred_type: str,
    row_count: int,
    unique_count: int,
) -> bool:
    if row_count < 5 or inferred_type == "boolean":
        return False
    non_null_count = int(series.notna().sum())
    if non_null_count == 0:
        return False
    uniqueness = unique_count / non_null_count
    if uniqueness < 0.98:
        return False
    # Continuous floats are usually measurements, not identifiers
    if inferred_type == "numerical" and pd.api.types.is_float_dtype(series):
        return False
    # Check monotonic integer sequence or ID-like string/integer uniqueness
    if inferred_type == "numerical" and pd.api.types.is_integer_dtype(series):
        clean = series.dropna()
        if clean.is_monotonic_increasing or clean.is_monotonic_decreasing:
            return True
    name_lower = col_name.lower()
    if any(tok in name_lower for tok in ("id", "uuid", "key", "code", "index", "ssn")):
        return True
    return inferred_type in ("categorical", "text") and uniqueness == 1.0


def profile_dataset(dataset_id: str, df: pd.DataFrame) -> DatasetProfileResponse:
    """Compute comprehensive dataset-level and column-level statistical profiles."""
    row_count = int(len(df))
    col_count = int(len(df.columns))
    memory_bytes = int(df.memory_usage(deep=True).sum())
    dup_rows = int(df.duplicated().sum())
    dup_pct = round((dup_rows / row_count) * 100.0, 2) if row_count > 0 else 0.0

    total_cells = row_count * col_count
    total_missing = int(df.isna().sum().sum())
    total_missing_pct = round((total_missing / total_cells) * 100.0, 2) if total_cells > 0 else 0.0

    type_counts: dict[str, int] = {}
    columns_profile: list[ColumnProfile] = []

    for col in df.columns:
        series = df[col]
        col_str = str(col)
        inferred_type = infer_column_type(series)
        type_counts[inferred_type] = type_counts.get(inferred_type, 0) + 1

        non_null = series.dropna()
        non_null_count = int(len(non_null))
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / row_count) * 100.0, 2) if row_count > 0 else 0.0
        unique_count = int(non_null.nunique())
        cardinality_ratio = round(unique_count / non_null_count, 4) if non_null_count > 0 else 0.0

        vc = non_null.value_counts().head(5)
        top_values = [
            {
                "value": str(idx)[:80],
                "count": int(cnt),
                "pct": round((int(cnt) / non_null_count) * 100.0, 2) if non_null_count > 0 else 0.0,
            }
            for idx, cnt in vc.items()
        ]

        is_constant = unique_count <= 1 and non_null_count > 0
        dominant_ratio = (int(vc.iloc[0]) / non_null_count) if (len(vc) > 0 and non_null_count > 0) else 0.0
        is_near_constant = (not is_constant) and (dominant_ratio >= settings.near_constant_threshold) and non_null_count >= 10

        mean = median = std = min_v = max_v = q25 = q75 = iqr = skew = kurt = None
        if inferred_type == "numerical":
            num_s = pd.to_numeric(series, errors="coerce").dropna()
            if len(num_s) > 0:
                mean = _safe_float(num_s.mean())
                median = _safe_float(num_s.median())
                std = _safe_float(num_s.std(ddof=1)) if len(num_s) > 1 else 0.0
                min_v = _safe_float(num_s.min())
                max_v = _safe_float(num_s.max())
                q25 = _safe_float(num_s.quantile(0.25))
                q75 = _safe_float(num_s.quantile(0.75))
                if q25 is not None and q75 is not None:
                    iqr = _safe_float(q75 - q25)
                if len(num_s) >= 3:
                    skew = _safe_float(num_s.skew())
                if len(num_s) >= 4:
                    kurt = _safe_float(num_s.kurt())

        columns_profile.append(
            ColumnProfile(
                name=col_str,
                inferred_type=inferred_type,
                pandas_dtype=str(series.dtype),
                non_null_count=non_null_count,
                missing_count=missing_count,
                missing_pct=missing_pct,
                unique_count=unique_count,
                cardinality_ratio=cardinality_ratio,
                top_values=top_values,
                mean=mean,
                median=median,
                std=std,
                min=min_v,
                max=max_v,
                q25=q25,
                q75=q75,
                iqr=iqr,
                skewness=skew,
                kurtosis=kurt,
                distribution_hint=_distribution_hint(series, inferred_type),
                is_constant=is_constant,
                is_near_constant=is_near_constant,
                is_potential_identifier=_is_potential_identifier(
                    col_str, series, inferred_type, row_count, unique_count
                ),
            )
        )

    return DatasetProfileResponse(
        dataset_id=dataset_id,
        row_count=row_count,
        column_count=col_count,
        memory_usage_bytes=memory_bytes,
        duplicate_row_count=dup_rows,
        duplicate_row_pct=dup_pct,
        total_missing_cells=total_missing,
        total_missing_pct=total_missing_pct,
        type_counts=type_counts,
        columns=columns_profile,
    )
