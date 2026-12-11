import json
import uuid

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from app.data_quality.analyzer import analyze_data_quality
from app.database import AnalysisRun, Dataset, DatasetVersion, Recommendation, TransformationLog, get_db
from app.decision_engine.engine import _confidence_band
from app.ingestion.loader import load_dataframe
from app.profiling.profiler import profile_dataset
from app.relationship_analysis.graph_builder import build_relationship_analysis
from app.reporting.canonical import CanonicalAuditReport, build_canonical_report
from app.reporting.markdown_renderer import render_markdown
from app.reporting.pdf_renderer import render_pdf
from app.schemas.analysis import (
    DataQualityResponse,
    DatasetProfileResponse,
    RelationshipAnalysisResponse,
)
from app.schemas.optimisation import DatasetVersionOut, TransformationLogOut
from app.schemas.semantic import SemanticAnalysisResponse
from app.schemas.validation import ValidationResponse
from app.validation.evaluator import compare_datasets, evaluate_downstream

router = APIRouter(prefix="/datasets/{dataset_id}", tags=["validation"])


def _get_dataset_and_latest_version(dataset_id: str, db: Session):
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")

    latest = (
        db.query(DatasetVersion)
        .filter(DatasetVersion.dataset_id == dataset.id)
        .order_by(DatasetVersion.version_number.desc())
        .first()
    )
    if not latest:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No dataset version found.")
    return dataset, latest


def _assemble_canonical_report(
    dataset_id: str,
    db: Session,
    force_recompute: bool = False,
) -> tuple[ValidationResponse, CanonicalAuditReport]:
    dataset, latest = _get_dataset_and_latest_version(dataset_id, db)
    excluded_cols = json.loads(dataset.excluded_modelling_columns_json or "[]")
    cache_signature = json.dumps(
        {
            "version": latest.version_number,
            "target": dataset.target_column,
            "excluded": excluded_cols,
        },
        sort_keys=True,
    )

    if not force_recompute:
        cached_run = (
            db.query(AnalysisRun)
            .filter(AnalysisRun.dataset_id == dataset.id, AnalysisRun.analysis_type == "canonical_report")
            .first()
        )
        if cached_run and cached_run.status == "completed" and cached_run.error_message == cache_signature:
            canonical = CanonicalAuditReport.model_validate_json(cached_run.result_json)
            val_resp = ValidationResponse(
                dataset_id=dataset.id,
                original_version_number=0,
                optimised_version_number=latest.version_number,
                has_optimised_version=(latest.version_number > 0),
                comparison=canonical.before_after_comparison["summary"],
                downstream_evaluation=canonical.ml_validation,
                report_markdown=None,
            )
            return val_resp, canonical

    orig_df = load_dataframe(dataset.file_path)
    opt_df = load_dataframe(latest.file_path)

    versions = (
        db.query(DatasetVersion)
        .filter(DatasetVersion.dataset_id == dataset.id)
        .order_by(DatasetVersion.version_number.asc())
        .all()
    )
    version_outs = [
        DatasetVersionOut(
            id=v.id,
            dataset_id=v.dataset_id,
            version_number=v.version_number,
            is_original=v.is_original,
            row_count=v.row_count,
            column_count=v.column_count,
            memory_usage_bytes=v.memory_usage_bytes,
            created_at=v.created_at,
        )
        for v in versions
    ]

    logs = (
        db.query(TransformationLog)
        .filter(TransformationLog.dataset_id == dataset.id)
        .order_by(TransformationLog.created_at.asc())
        .all()
    )
    log_outs = [
        TransformationLogOut(
            id=l.id,
            dataset_id=l.dataset_id,
            source_version_id=l.source_version_id,
            target_version_id=l.target_version_id,
            transformation_type=l.transformation_type,
            affected_columns=json.loads(l.affected_columns_json),
            parameters=json.loads(l.parameters_json),
            affected_rows=l.affected_rows,
            approval_status=l.approval_status,
            execution_status=l.execution_status,
            created_at=l.created_at,
        )
        for l in logs
    ]

    excluded_cols = json.loads(dataset.excluded_modelling_columns_json or "[]")
    comparison = compare_datasets(orig_df, opt_df, len(log_outs))
    evaluation = evaluate_downstream(
        orig_df, opt_df, dataset.target_column, excluded_modelling_columns=excluded_cols
    )

    def _load_run(atype: str):
        run = (
            db.query(AnalysisRun)
            .filter(AnalysisRun.dataset_id == dataset.id, AnalysisRun.analysis_type == atype)
            .first()
        )
        return json.loads(run.result_json) if (run and run.status == "completed") else None

    prof_json = _load_run("profile")
    profile = DatasetProfileResponse(**prof_json) if prof_json else profile_dataset(dataset.id, orig_df)

    qual_json = _load_run("quality")
    quality = DataQualityResponse(**qual_json) if qual_json else analyze_data_quality(dataset.id, orig_df, profile)

    rel_json = _load_run("relationships")
    relationships = (
        RelationshipAnalysisResponse(**rel_json)
        if rel_json
        else build_relationship_analysis(dataset.id, orig_df, profile, dataset.target_column)
    )

    sem_json = _load_run("semantic")
    semantic = SemanticAnalysisResponse(**sem_json) if sem_json else None

    recs = (
        db.query(Recommendation)
        .filter(Recommendation.dataset_id == dataset.id)
        .order_by(Recommendation.created_at.asc())
        .all()
    )
    recs_list = [
        {
            "id": r.id,
            "feature_name": r.feature_name,
            "decision_category": r.decision_category,
            "risk_level": r.risk_level,
            "confidence_score": r.confidence_score,
            "confidence_band": _confidence_band(r.confidence_score),
            "status": r.status,
            "execution_status": r.execution_status,
            "explanation": r.explanation,
            "suggested_action": json.loads(r.suggested_action_json),
        }
        for r in recs
    ]

    canonical = build_canonical_report(
        dataset=dataset,
        versions=version_outs,
        transformations=log_outs,
        comparison=comparison,
        evaluation=evaluation,
        profile=profile,
        quality=quality,
        relationships=relationships,
        semantic=semantic,
        recommendations=recs_list,
    )
    report_md = render_markdown(canonical)

    # Cache canonical report keyed by (version, target, excluded_cols) for instant MD/PDF/JSON downloads
    existing_cache = (
        db.query(AnalysisRun)
        .filter(AnalysisRun.dataset_id == dataset.id, AnalysisRun.analysis_type == "canonical_report")
        .first()
    )
    if existing_cache:
        existing_cache.result_json = canonical.model_dump_json()
        existing_cache.status = "completed"
        existing_cache.error_message = cache_signature
    else:
        db.add(
            AnalysisRun(
                id=str(uuid.uuid4()),
                dataset_id=dataset.id,
                analysis_type="canonical_report",
                status="completed",
                result_json=canonical.model_dump_json(),
                error_message=cache_signature,
            )
        )
    db.commit()

    val_resp = ValidationResponse(
        dataset_id=dataset.id,
        original_version_number=0,
        optimised_version_number=latest.version_number,
        has_optimised_version=(latest.version_number > 0),
        comparison=comparison,
        downstream_evaluation=evaluation,
        report_markdown=report_md,
    )
    return val_resp, canonical


@router.post("/validate", response_model=ValidationResponse)
def validate_optimisation(dataset_id: str, db: Session = Depends(get_db)) -> ValidationResponse:
    """Compare original vs latest optimised dataset and run optional downstream evaluation."""
    val_resp, _ = _assemble_canonical_report(dataset_id, db, force_recompute=True)
    return val_resp


@router.get("/report")
def download_markdown_report(dataset_id: str, db: Session = Depends(get_db)):
    """Download the complete technical audit report as Markdown."""
    _, canonical = _assemble_canonical_report(dataset_id, db)
    md = render_markdown(canonical)
    return Response(
        content=md,
        media_type="text/markdown",
        headers={
            "Content-Disposition": f'attachment; filename="audit_report_{dataset_id[:8]}.md"'
        },
    )


@router.get("/report/pdf")
def download_pdf_report(dataset_id: str, db: Session = Depends(get_db)):
    """Download the complete technical audit report as a formatted PDF."""
    _, canonical = _assemble_canonical_report(dataset_id, db)
    pdf_bytes = render_pdf(canonical)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="audit_report_{dataset_id[:8]}.pdf"'
        },
    )


@router.get("/report/json")
def download_json_report(dataset_id: str, db: Session = Depends(get_db)):
    """Download the structured canonical audit report as JSON."""
    _, canonical = _assemble_canonical_report(dataset_id, db)
    return Response(
        content=canonical.model_dump_json(indent=2),
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="audit_report_{dataset_id[:8]}.json"'
        },
    )
