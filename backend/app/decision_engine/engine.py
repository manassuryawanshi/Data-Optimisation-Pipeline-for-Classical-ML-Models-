from typing import Any

from app.schemas.analysis import DataQualityResponse, DatasetProfileResponse, RelationshipAnalysisResponse
from app.schemas.semantic import SemanticAnalysisResponse


def _confidence_band(score: float) -> str:
    if score >= 0.85:
        return "high"
    if score >= 0.50:
        return "medium"
    return "low"


def generate_recommendations(
    profile: DatasetProfileResponse,
    quality: DataQualityResponse,
    relationships: RelationshipAnalysisResponse,
    semantic: SemanticAnalysisResponse | None = None,
    target_column: str | None = None,
) -> list[dict[str, Any]]:
    """
    Fuse data-quality, statistical, semantic, and target-relevance evidence into
    structured recommendations across KEEP, REMOVE, TRANSFORM, COMBINE, REVIEW.
    """
    recs: list[dict[str, Any]] = []
    target_mi_map = {
        item["feature"]: item for item in relationships.target_associations
    }
    sem_col_map = {}
    sem_hyp_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    if semantic and semantic.status == "completed":
        sem_col_map = {c.column_name: c.model_dump() for c in semantic.column_interpretations}
        for vh in semantic.verified_hypotheses:
            pair_key = tuple(sorted([vh.hypothesis.source_feature, vh.hypothesis.related_feature]))
            sem_hyp_by_pair[(pair_key[0], pair_key[1])] = vh.model_dump()

    vif_map = {v.feature: v for v in relationships.vif_scores}
    flagged_columns: set[str] = set()

    # 1. Dataset-level duplicate rows
    for f in quality.findings:
        if f.issue_type == "duplicate_rows":
            recs.append(
                {
                    "feature_name": "__dataset__",
                    "decision_category": "TRANSFORM",
                    "explanation": f.description,
                    "statistical_evidence": f.supporting_statistics,
                    "semantic_evidence": None,
                    "risk_level": "medium",
                    "confidence_score": 0.92,
                    "expected_impact": "Removes exact duplicate observations without altering schema.",
                    "suggested_action": {"action": "drop_duplicate_rows"},
                }
            )

    # 2. Exact duplicate columns -> REMOVE one (high risk, requires approval)
    handled_pairs: set[tuple[str, str]] = set()
    for cluster in relationships.redundancy_clusters:
        if cluster.reason == "exact_duplicate" and len(cluster.features) >= 2:
            keep_col = cluster.features[0]
            if target_column in cluster.features:
                keep_col = target_column
            for drop_col in cluster.features:
                if drop_col == keep_col:
                    continue
                pair_key = tuple(sorted([keep_col, drop_col]))
                handled_pairs.add((pair_key[0], pair_key[1]))
                flagged_columns.add(drop_col)
                recs.append(
                    {
                        "feature_name": drop_col,
                        "decision_category": "REMOVE",
                        "explanation": f"Column '{drop_col}' is an exact duplicate of '{keep_col}' across all rows.",
                        "statistical_evidence": cluster.evidence,
                        "semantic_evidence": sem_col_map.get(drop_col),
                        "risk_level": "high",
                        "confidence_score": 0.98,
                        "expected_impact": f"Eliminates 100% redundant column '{drop_col}' while preserving '{keep_col}'.",
                        "suggested_action": {"action": "drop_column", "column": drop_col, "duplicate_of": keep_col},
                    }
                )

    # 3. Verified mathematically dependent pairs from Semantic + Python verification
    for pair_key, vh in sem_hyp_by_pair.items():
        if pair_key in handled_pairs:
            continue
        if vh.get("distinction_category") == "mathematically_dependent" and vh.get("verification_status") == "verified":
            c1, c2 = pair_key
            # Prefer keeping target or higher target-MI feature
            if target_column == c2:
                keep_col, drop_col = c2, c1
            elif target_column == c1:
                keep_col, drop_col = c1, c2
            else:
                mi1 = target_mi_map.get(c1, {}).get("mutual_information", 0.0)
                mi2 = target_mi_map.get(c2, {}).get("mutual_information", 0.0)
                keep_col, drop_col = (c1, c2) if mi1 >= mi2 else (c2, c1)

            handled_pairs.add(pair_key)
            flagged_columns.add(drop_col)
            recs.append(
                {
                    "feature_name": drop_col,
                    "decision_category": "REMOVE",
                    "explanation": (
                        f"Semantic analysis and Python verification confirmed '{drop_col}' is mathematically "
                        f"dependent on '{keep_col}' ({vh.get('verification_summary')})."
                    ),
                    "statistical_evidence": vh.get("verification_metrics", {}),
                    "semantic_evidence": vh.get("hypothesis"),
                    "risk_level": "high",
                    "confidence_score": 0.89,
                    "expected_impact": "Reduces multicollinearity (VIF) and feature redundancy.",
                    "suggested_action": {"action": "drop_column", "column": drop_col, "derived_from": keep_col},
                }
            )

    # 4. High correlation clusters without verified mathematical equivalence -> REVIEW (never auto-remove!)
    for cluster in relationships.redundancy_clusters:
        if cluster.reason != "exact_duplicate" and len(cluster.features) >= 2:
            # Check if all pairs already handled
            unhandled = [
                f for f in cluster.features if f != target_column and f not in flagged_columns
            ]
            if len(unhandled) >= 1 and len(cluster.features) >= 2:
                pair_str = ", ".join(cluster.features)
                for feat in unhandled[:1]:
                    flagged_columns.add(feat)
                    recs.append(
                        {
                            "feature_name": feat,
                            "decision_category": "REVIEW",
                            "explanation": (
                                f"Features [{pair_str}] are strongly correlated ({cluster.reason}). "
                                "Correlation alone does not justify automatic removal; review domain necessity."
                            ),
                            "statistical_evidence": {
                                "cluster": cluster.features,
                                "vif": vif_map[feat].vif if feat in vif_map else None,
                                "target_relevance": target_mi_map.get(feat),
                            },
                            "semantic_evidence": sem_col_map.get(feat),
                            "risk_level": "medium",
                            "confidence_score": 0.72,
                            "expected_impact": "Prevents unintended information loss from correlated but distinct features.",
                            "suggested_action": {"action": "review_collinearity", "cluster": cluster.features},
                        }
                    )

    # 5. Column-level quality & profiling recommendations
    for col in profile.columns:
        name = col.name
        if name == target_column:
            recs.append(
                {
                    "feature_name": name,
                    "decision_category": "KEEP",
                    "explanation": f"'{name}' is designated as the target column and is protected from removal.",
                    "statistical_evidence": {"inferred_type": col.inferred_type, "missing_pct": col.missing_pct},
                    "semantic_evidence": sem_col_map.get(name),
                    "risk_level": "low",
                    "confidence_score": 0.99,
                    "expected_impact": "Preserves target variable for downstream validation.",
                    "suggested_action": {"action": "keep_column", "column": name},
                }
            )
            continue

        if col.is_constant:
            flagged_columns.add(name)
            recs.append(
                {
                    "feature_name": name,
                    "decision_category": "REMOVE",
                    "explanation": f"Column '{name}' is constant (only {col.unique_count} unique value) and carries zero variance.",
                    "statistical_evidence": {"unique_count": col.unique_count, "non_null_count": col.non_null_count},
                    "semantic_evidence": sem_col_map.get(name),
                    "risk_level": "high",
                    "confidence_score": 0.97,
                    "expected_impact": "Removes uninformative zero-variance feature.",
                    "suggested_action": {"action": "drop_column", "column": name},
                }
            )
            continue

        if col.is_potential_identifier:
            flagged_columns.add(name)
            recs.append(
                {
                    "feature_name": name,
                    "decision_category": "REVIEW",
                    "explanation": (
                        f"Column '{name}' has {round(col.cardinality_ratio * 100, 1)}% uniqueness and behaves like an identifier. "
                        "Recommended to exclude from ML model training while preserving it in exported CSVs for record traceability."
                    ),
                    "statistical_evidence": {"unique_count": col.unique_count, "cardinality_ratio": col.cardinality_ratio},
                    "semantic_evidence": sem_col_map.get(name),
                    "risk_level": "low",
                    "confidence_score": 0.84,
                    "expected_impact": "Prevents overfitting on arbitrary IDs while preserving full record traceability in exports.",
                    "suggested_action": {"action": "exclude_from_modelling", "column": name},
                }
            )

        if col.missing_count > 0:
            flagged_columns.add(name)
            if col.missing_pct >= 50.0:
                recs.append(
                    {
                        "feature_name": name,
                        "decision_category": "REVIEW",
                        "explanation": f"Column '{name}' has {col.missing_pct}% missing values. High missingness may warrant dropping or missing-indicator encoding.",
                        "statistical_evidence": {"missing_count": col.missing_count, "missing_pct": col.missing_pct},
                        "semantic_evidence": sem_col_map.get(name),
                        "risk_level": "high",
                        "confidence_score": 0.78,
                        "expected_impact": "Prevents unreliable imputation on sparse column.",
                        "suggested_action": {"action": "drop_column", "column": name},
                    }
                )
            else:
                if col.inferred_type == "numerical":
                    strategy = "impute_median" if (col.skewness is not None and abs(col.skewness) >= 1.0) else "impute_mean"
                else:
                    strategy = "impute_mode"
                recs.append(
                    {
                        "feature_name": name,
                        "decision_category": "TRANSFORM",
                        "explanation": f"Column '{name}' has {col.missing_count} missing values ({col.missing_pct}%). Recommend {strategy.replace('_', ' ')}.",
                        "statistical_evidence": {
                            "missing_count": col.missing_count,
                            "missing_pct": col.missing_pct,
                            "skewness": col.skewness,
                        },
                        "semantic_evidence": sem_col_map.get(name),
                        "risk_level": "low",
                        "confidence_score": 0.91,
                        "expected_impact": "Eliminates null values while respecting distribution shape.",
                        "suggested_action": {"action": strategy, "column": name},
                    }
                )

        # Skewed / outlier-heavy numerical feature -> TRANSFORM (robust scaling or winsorize)
        if col.inferred_type == "numerical" and col.skewness is not None and abs(col.skewness) >= 2.0 and name not in flagged_columns:
            flagged_columns.add(name)
            recs.append(
                {
                    "feature_name": name,
                    "decision_category": "TRANSFORM",
                    "explanation": f"Numerical feature '{name}' is strongly skewed (skewness={col.skewness}). Robust scaling or IQR capping can stabilize downstream models.",
                    "statistical_evidence": {"skewness": col.skewness, "iqr": col.iqr, "std": col.std},
                    "semantic_evidence": sem_col_map.get(name),
                    "risk_level": "low",
                    "confidence_score": 0.76,
                    "expected_impact": "Reduces sensitivity to extreme values.",
                    "suggested_action": {"action": "winsorize_iqr", "column": name},
                }
            )

        # Clean informative feature -> KEEP
        if name not in flagged_columns:
            mi_info = target_mi_map.get(name)
            recs.append(
                {
                    "feature_name": name,
                    "decision_category": "KEEP",
                    "explanation": f"Column '{name}' has no major quality or redundancy issues detected.",
                    "statistical_evidence": {
                        "inferred_type": col.inferred_type,
                        "missing_pct": col.missing_pct,
                        "target_relevance": mi_info,
                    },
                    "semantic_evidence": sem_col_map.get(name),
                    "risk_level": "low",
                    "confidence_score": 0.88,
                    "expected_impact": "Retains clean feature.",
                    "suggested_action": {"action": "keep_column", "column": name},
                }
            )

    for rec in recs:
        rec["confidence_band"] = _confidence_band(rec["confidence_score"])

    return recs
