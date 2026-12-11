import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from statsmodels.stats.outliers_influence import variance_inflation_factor

from app.schemas.analysis import DatasetProfileResponse, StatisticalPair, VIFEntry


def _clean_num(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 4)
    except (TypeError, ValueError):
        return None


def compute_correlation_matrices(
    df: pd.DataFrame,
    numerical_cols: list[str],
) -> tuple[dict[str, dict[str, float | None]], dict[str, dict[str, float | None]]]:
    """Compute Pearson and Spearman correlation matrices for numerical columns."""
    if len(numerical_cols) == 0:
        return {}, {}

    num_df = df[numerical_cols].apply(pd.to_numeric, errors="coerce")
    pearson_df = num_df.corr(method="pearson")
    spearman_df = num_df.corr(method="spearman")

    def to_dict(mat: pd.DataFrame) -> dict[str, dict[str, float | None]]:
        return {
            str(r): {str(c): _clean_num(mat.loc[r, c]) for c in mat.columns}
            for r in mat.index
        }

    return to_dict(pearson_df), to_dict(spearman_df)


def compute_vif(df: pd.DataFrame, numerical_cols: list[str], max_cols: int = 80) -> list[VIFEntry]:
    """Compute Variance Inflation Factor for non-constant numerical features."""
    if len(numerical_cols) < 2:
        return []
    numerical_cols = numerical_cols[:max_cols]

    num_df = df[numerical_cols].apply(pd.to_numeric, errors="coerce")
    # Drop columns that are all-NaN or constant
    valid_cols = [c for c in numerical_cols if num_df[c].dropna().nunique() > 1]
    if len(valid_cols) < 2:
        return []

    clean_df = num_df[valid_cols].dropna()
    if len(clean_df) < len(valid_cols) + 2:
        # Fallback: median impute to allow VIF estimation when rows have sparse missingness
        clean_df = num_df[valid_cols].fillna(num_df[valid_cols].median())

    if len(clean_df) < 5:
        return []

    # Standardize to improve numerical stability, then add intercept
    stds = clean_df.std(ddof=0)
    non_zero_cols = [c for c in valid_cols if stds[c] > 1e-12]
    if len(non_zero_cols) < 2:
        return []

    scaled = (clean_df[non_zero_cols] - clean_df[non_zero_cols].mean()) / stds[non_zero_cols]
    X = np.column_stack([np.ones(len(scaled)), scaled.to_numpy(dtype=float)])

    entries: list[VIFEntry] = []
    for idx, col in enumerate(non_zero_cols):
        try:
            with np.errstate(divide="ignore", invalid="ignore"):
                vif_val = float(variance_inflation_factor(X, idx + 1))
            if math.isinf(vif_val) or math.isnan(vif_val) or vif_val > 1e6:
                entries.append(VIFEntry(feature=col, vif=None, is_infinite=True, multicollinearity_risk="high"))
            else:
                risk = "high" if vif_val >= 10.0 else ("moderate" if vif_val >= 5.0 else "low")
                entries.append(
                    VIFEntry(
                        feature=col,
                        vif=round(vif_val, 3),
                        is_infinite=False,
                        multicollinearity_risk=risk,
                    )
                )
        except Exception:
            entries.append(VIFEntry(feature=col, vif=None, is_infinite=True, multicollinearity_risk="high"))

    entries.sort(key=lambda e: (not e.is_infinite, -(e.vif or 0.0)))
    return entries


def _encode_series_for_mi(series: pd.Series, inferred_type: str) -> tuple[np.ndarray, bool]:
    """Encode a pandas Series for mutual information; returns (values, is_discrete)."""
    if inferred_type == "numerical":
        num = pd.to_numeric(series, errors="coerce")
        med = num.median()
        filled = num.fillna(0.0 if pd.isna(med) else med)
        return filled.to_numpy(dtype=float), False
    codes, _ = pd.factorize(series.fillna("__MISSING__").astype(str))
    return codes.astype(int), True


def compute_mutual_information_pairs(
    df: pd.DataFrame,
    profile: DatasetProfileResponse,
    pearson_matrix: dict[str, dict[str, float | None]],
    spearman_matrix: dict[str, dict[str, float | None]],
    max_cols: int = 30,
) -> list[StatisticalPair]:
    """Compute pairwise mutual information & combined relationship pairs."""
    type_map = {c.name: c.inferred_type for c in profile.columns}
    # Skip high-cardinality text/ID columns for pairwise MI to keep computation fast & meaningful
    eligible_cols = [
        c.name
        for c in profile.columns
        if c.inferred_type in ("numerical", "categorical", "boolean") and not c.is_constant
    ][:max_cols]

    if len(eligible_cols) < 2:
        return []

    sample_df = df[eligible_cols].head(5000)
    encoded: dict[str, tuple[np.ndarray, bool]] = {
        c: _encode_series_for_mi(sample_df[c], type_map[c]) for c in eligible_cols
    }

    pairs: list[StatisticalPair] = []
    for i in range(len(eligible_cols)):
        c1 = eligible_cols[i]
        x_arr, x_disc = encoded[c1]
        for j in range(i + 1, len(eligible_cols)):
            c2 = eligible_cols[j]
            y_arr, y_disc = encoded[c2]

            try:
                if y_disc:
                    mi = float(
                        mutual_info_classif(
                            x_arr.reshape(-1, 1),
                            y_arr,
                            discrete_features=[x_disc],
                            random_state=42,
                        )[0]
                    )
                else:
                    mi = float(
                        mutual_info_regression(
                            x_arr.reshape(-1, 1),
                            y_arr,
                            discrete_features=[x_disc],
                            random_state=42,
                        )[0]
                    )
            except Exception:
                mi = 0.0

            mi_clean = round(max(0.0, mi), 4)
            p_val = pearson_matrix.get(c1, {}).get(c2)
            s_val = spearman_matrix.get(c1, {}).get(c2)

            max_corr = max(abs(p_val or 0.0), abs(s_val or 0.0))
            mi_norm = min(1.0, mi_clean / 1.5)
            strength = round(max(max_corr, mi_norm), 4)

            if strength >= 0.25:
                if max_corr >= 0.85:
                    rel_type = "strong_linear_or_monotonic"
                elif max_corr >= 0.5:
                    rel_type = "moderate_correlation"
                elif mi_clean >= 0.35:
                    rel_type = "non_linear_dependency"
                else:
                    rel_type = "weak_association"

                pairs.append(
                    StatisticalPair(
                        source=c1,
                        target=c2,
                        pearson=p_val,
                        spearman=s_val,
                        mutual_information=mi_clean,
                        relationship_strength=strength,
                        relationship_type=rel_type,
                    )
                )

    pairs.sort(key=lambda p: p.relationship_strength, reverse=True)
    return pairs


def compute_target_associations(
    df: pd.DataFrame,
    profile: DatasetProfileResponse,
    target_column: str | None,
) -> list[dict[str, Any]]:
    """Compute feature-to-target mutual information and correlation if target is selected."""
    if not target_column or target_column not in df.columns:
        return []

    type_map = {c.name: c.inferred_type for c in profile.columns}
    target_type = type_map.get(target_column, "categorical")
    sample_df = df.head(5000)
    y_arr, y_disc = _encode_series_for_mi(sample_df[target_column], target_type)
    if target_type == "categorical" and sample_df[target_column].nunique() <= 20:
        y_disc = True

    results: list[dict[str, Any]] = []
    for c in profile.columns:
        if c.name == target_column or c.is_constant:
            continue
        if c.inferred_type not in ("numerical", "categorical", "boolean"):
            continue
        x_arr, x_disc = _encode_series_for_mi(sample_df[c.name], c.inferred_type)
        try:
            if y_disc:
                mi = float(
                    mutual_info_classif(
                        x_arr.reshape(-1, 1), y_arr, discrete_features=[x_disc], random_state=42
                    )[0]
                )
            else:
                mi = float(
                    mutual_info_regression(
                        x_arr.reshape(-1, 1), y_arr, discrete_features=[x_disc], random_state=42
                    )[0]
                )
        except Exception:
            mi = 0.0

        pearson_val = None
        if c.inferred_type == "numerical" and target_type == "numerical":
            pearson_val = _clean_num(
                pd.to_numeric(sample_df[c.name], errors="coerce").corr(
                    pd.to_numeric(sample_df[target_column], errors="coerce")
                )
            )

        results.append(
            {
                "feature": c.name,
                "inferred_type": c.inferred_type,
                "mutual_information": round(max(0.0, mi), 4),
                "pearson_with_target": pearson_val,
            }
        )

    results.sort(key=lambda r: r["mutual_information"], reverse=True)
    return results


def check_distribution_similarity(s1: pd.Series, s2: pd.Series) -> float | None:
    """Return KS-test p-value on z-normalized numerical distributions."""
    a = pd.to_numeric(s1, errors="coerce").dropna()
    b = pd.to_numeric(s2, errors="coerce").dropna()
    if len(a) < 10 or len(b) < 10:
        return None
    if a.std() == 0 or b.std() == 0:
        return None
    a_norm = (a - a.mean()) / a.std()
    b_norm = (b - b.mean()) / b.std()
    _, p_val = ks_2samp(a_norm, b_norm)
    return round(float(p_val), 4)
