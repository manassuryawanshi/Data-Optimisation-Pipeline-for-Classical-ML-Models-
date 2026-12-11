import hashlib
import json
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
from pydantic import BaseModel, Field

from app.config import settings
from app.schemas.analysis import (
    DataQualityResponse,
    DatasetProfileResponse,
    RelationshipAnalysisResponse,
)
from app.schemas.optimisation import DatasetVersionOut, TransformationLogOut
from app.schemas.semantic import SemanticAnalysisResponse
from app.schemas.validation import DatasetComparison, DownstreamEvaluationResult


class CanonicalColumnRow(BaseModel):
    original_name: str
    final_name: str
    data_type: str
    semantic_type: str | None = None
    feature_role: str | None = None
    missing_count: int
    missing_pct: float
    unique_count: int
    statistical_summary: str
    semantic_interpretation: str | None = None
    confidence: str | None = None
    uncertainty_notes: str | None = None


class CanonicalAuditReport(BaseModel):
    report_id: str
    generated_at: str
    executive_summary: dict[str, Any]
    ingestion_audit: dict[str, Any]
    column_profiling: list[CanonicalColumnRow] = Field(default_factory=list)
    data_quality: dict[str, Any]
    statistical_relationships: dict[str, Any]
    semantic_intelligence: dict[str, Any]
    recommendations: list[dict[str, Any]] = Field(default_factory=list)
    optimisation_lineage: dict[str, Any]
    before_after_comparison: dict[str, Any]
    ml_validation: dict[str, Any]
    reproducibility_metadata: dict[str, Any]
    limitations_and_issues: list[str] = Field(default_factory=list)


def _compute_file_sha256(path_str: str | None) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_canonical_report(
    dataset: Any,
    versions: list[DatasetVersionOut],
    transformations: list[TransformationLogOut],
    comparison: DatasetComparison,
    evaluation: DownstreamEvaluationResult,
    profile: DatasetProfileResponse,
    quality: DataQualityResponse,
    relationships: RelationshipAnalysisResponse,
    semantic: SemanticAnalysisResponse | None,
    recommendations: list[dict[str, Any]],
) -> CanonicalAuditReport:
    """Build the single canonical audit report object shared across MD, PDF, and JSON."""
    report_id = str(uuid.uuid4())[:12]
    generated_at = datetime.now(timezone.utc).isoformat()
    import_meta = json.loads(dataset.import_metadata_json) if dataset.import_metadata_json else {}
    latest_ver = versions[-1].version_number if versions else 0

    sem_col_map: dict[str, Any] = {}
    if semantic and semantic.status == "completed":
        sem_col_map = {c.column_name: c for c in semantic.column_interpretations}

    header_suggestions = {
        hs.get("suggested_name"): hs for hs in import_meta.get("header_suggestions", [])
    }

    # Section 3: Every column (never omitted)
    col_rows: list[CanonicalColumnRow] = []
    for col in profile.columns:
        hs = header_suggestions.get(col.name)
        orig_name = hs["original_label"] if hs else col.name
        sem_c = sem_col_map.get(col.name)
        if col.inferred_type == "numerical" and col.mean is not None:
            stat_sum = f"mean={col.mean}, med={col.median}, std={col.std}, min={col.min}, max={col.max}"
        else:
            top_v = col.top_values[0]["value"] if col.top_values else "—"
            stat_sum = f"top='{top_v}', card_ratio={col.cardinality_ratio}"

        col_rows.append(
            CanonicalColumnRow(
                original_name=orig_name,
                final_name=col.name,
                data_type=f"{col.inferred_type} ({col.pandas_dtype})",
                semantic_type=sem_c.feature_role if sem_c else None,
                feature_role=sem_c.feature_role if sem_c else None,
                missing_count=col.missing_count,
                missing_pct=col.missing_pct,
                unique_count=col.unique_count,
                statistical_summary=stat_sum,
                semantic_interpretation=sem_c.semantic_meaning if sem_c else None,
                confidence=(
                    f"LLM {round(sem_c.llm_confidence * 100)}%"
                    if sem_c
                    else (hs["confidence"] if hs else None)
                ),
                uncertainty_notes=sem_c.uncertainty_note if sem_c else (hs["evidence"] if hs else None),
            )
        )

    # Section 4: Quality findings + checks with no issues
    detected_issue_types = {f.issue_type for f in quality.findings}
    all_check_types = [
        ("duplicate_rows", "Duplicate row detection"),
        ("duplicate_column", "Exact duplicate column detection"),
        ("near_duplicate_column", "Near-duplicate column detection"),
        ("missing_values", "Missing-value detection"),
        ("constant_feature", "Constant column detection"),
        ("near_constant_feature", "Near-constant column detection"),
        ("potential_identifier", "Identifier column detection"),
        ("outliers", "IQR & Z-score outlier detection"),
        ("invalid_dates", "Invalid datetime detection"),
        ("mixed_data_types", "Mixed data-type detection"),
    ]
    checks_passed = [label for code, label in all_check_types if code not in detected_issue_types]

    # Section 9: Assessment of changes
    change_assessments = [
        {
            "metric": "Rows",
            "original": comparison.original_rows,
            "optimised": comparison.optimised_rows,
            "delta": comparison.optimised_rows - comparison.original_rows,
            "assessment": "beneficial" if comparison.duplicate_reduction_pct > 0 else "neutral",
        },
        {
            "metric": "Columns",
            "original": comparison.original_columns,
            "optimised": comparison.optimised_columns,
            "delta": comparison.optimised_columns - comparison.original_columns,
            "assessment": "beneficial" if comparison.removed_columns else "neutral",
        },
        {
            "metric": "Missing Cells",
            "original": comparison.original_missing_cells,
            "optimised": comparison.optimised_missing_cells,
            "delta": comparison.optimised_missing_cells - comparison.original_missing_cells,
            "assessment": "beneficial" if comparison.missing_reduction_pct > 0 else "neutral",
        },
        {
            "metric": "Duplicate Rows",
            "original": comparison.original_duplicate_rows,
            "optimised": comparison.optimised_duplicate_rows,
            "delta": comparison.optimised_duplicate_rows - comparison.original_duplicate_rows,
            "assessment": "beneficial" if comparison.duplicate_reduction_pct > 0 else "neutral",
        },
        {
            "metric": "Memory (Bytes)",
            "original": comparison.original_memory_bytes,
            "optimised": comparison.optimised_memory_bytes,
            "delta": comparison.optimised_memory_bytes - comparison.original_memory_bytes,
            "assessment": "beneficial" if comparison.memory_reduction_pct > 0 else "neutral",
        },
    ]

    # Section 12: Honest limitations
    limitations = [
        "Pairwise Mutual Information is capped at 30 eligible non-constant columns and 5,000 sampled rows.",
        "Statistical correlation does not prove causation or justify automatic feature removal.",
    ]
    if latest_ver == 0:
        limitations.append("No optimised version (v1+) has been created yet; comparison reflects v0 against itself.")
    if not semantic or semantic.status != "completed":
        limitations.append(
            f"Semantic analysis status is '{semantic.status if semantic else 'not_run'}'; interpretations were not completed via local LLM."
        )
    if not evaluation.available:
        limitations.append(f"Supervised ML validation was not performed: {evaluation.note}")
    if import_meta.get("warnings"):
        limitations.extend(import_meta["warnings"])

    file_hash = import_meta.get("file_sha256") or _compute_file_sha256(
        dataset.source_file_path or dataset.file_path
    )

    return CanonicalAuditReport(
        report_id=report_id,
        generated_at=generated_at,
        executive_summary={
            "dataset_name": dataset.original_filename,
            "domain_summary": (
                semantic.overall_domain_summary
                if semantic and semantic.status == "completed"
                else dataset.description or "Domain not specified"
            ),
            "original_format": import_meta.get("detected_format", "csv"),
            "original_dimensions": f"{comparison.original_rows} rows x {comparison.original_columns} columns",
            "optimised_dimensions": f"{comparison.optimised_rows} rows x {comparison.optimised_columns} columns",
            "target_column": dataset.target_column or "None (Unsupervised)",
            "quality_findings_total": quality.total_findings,
            "high_severity_findings": quality.high_severity_count,
            "transformations_applied": comparison.transformation_count,
            "semantic_status": semantic.status if semantic else "not_run",
        },
        ingestion_audit={
            "original_filename": dataset.original_filename,
            "detected_format": import_meta.get("detected_format", "csv"),
            "parser": import_meta.get("parser", "pandas.read_csv"),
            "encoding": import_meta.get("encoding", "utf-8"),
            "delimiter": import_meta.get("delimiter"),
            "has_header": import_meta.get("has_header", True),
            "header_source": import_meta.get("header_source", "original"),
            "header_suggestions": import_meta.get("header_suggestions", []),
            "worksheet": import_meta.get("worksheet"),
            "selected_zip_entry": import_meta.get("selected_zip_entry"),
            "import_warnings": import_meta.get("warnings", []),
            "original_preserved_immutable": True,
        },
        column_profiling=col_rows,
        data_quality={
            "total_findings": quality.total_findings,
            "high_severity_count": quality.high_severity_count,
            "medium_severity_count": quality.medium_severity_count,
            "low_severity_count": quality.low_severity_count,
            "findings": [f.model_dump() for f in quality.findings],
            "checks_with_no_issues": checks_passed,
        },
        statistical_relationships={
            "numerical_columns_count": len(relationships.numerical_columns),
            "top_pairs": [p.model_dump() for p in relationships.mutual_info_pairs[:25]],
            "vif_scores": [v.model_dump() for v in relationships.vif_scores],
            "redundancy_clusters": [c.model_dump() for c in relationships.redundancy_clusters],
            "target_associations": relationships.target_associations,
            "sampling_limitations": "Pairwise Mutual Information evaluated on up to 30 eligible columns and 5,000 rows.",
        },
        semantic_intelligence={
            "status": semantic.status if semantic else "not_run",
            "model_used": semantic.model_used if semantic else settings.ollama_model,
            "ollama_available": semantic.ollama_available if semantic else False,
            "overall_domain_summary": semantic.overall_domain_summary if semantic else None,
            "column_interpretations": (
                [c.model_dump() for c in semantic.column_interpretations] if semantic else []
            ),
            "verified_hypotheses": (
                [vh.model_dump() for vh in semantic.verified_hypotheses] if semantic else []
            ),
            "error_message": semantic.error_message if semantic else None,
        },
        recommendations=recommendations,
        optimisation_lineage={
            "versions": [v.model_dump(mode="json") for v in versions],
            "applied_transformations": [t.model_dump(mode="json") for t in transformations],
            "skipped_or_rejected_recommendations": [
                {
                    "feature_name": r["feature_name"],
                    "decision_category": r["decision_category"],
                    "status": r["status"],
                    "execution_status": r["execution_status"],
                }
                for r in recommendations
                if r["status"] == "rejected" or r["execution_status"] in ("skipped", "failed")
            ],
        },
        before_after_comparison={
            "original_version": 0,
            "optimised_version": latest_ver,
            "summary": comparison.model_dump(),
            "assessments": change_assessments,
        },
        ml_validation=evaluation.model_dump(),
        reproducibility_metadata={
            "dataset_id": dataset.id,
            "source_file_sha256": file_hash,
            "latest_version": latest_ver,
            "analysis_timestamp": generated_at,
            "tabularoptima_version": settings.app_version,
            "python_version": platform.python_version(),
            "library_versions": {
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
                "statsmodels": statsmodels.__version__,
            },
            "ollama_model": settings.ollama_model,
            "random_seed": 42,
            "sampling_limits": {"mutual_info_max_cols": 30, "mutual_info_max_rows": 5000},
        },
        limitations_and_issues=limitations,
    )
